import torch
import torch.optim as optim
import torch.nn.functional as F
import Actor_Network as A
import Critic_Network as C

class SACAgent:
    def __init__(self, state_dim, action_dim, device):

        self.device = device

        # Actor
        self.actor = A.Actor(state_dim, action_dim).to(device)

        # Critic (twin Q inside)
        self.critic = C.Critic(state_dim, action_dim).to(device)
        self.critic_target = C.Critic(state_dim, action_dim).to(device)

        self.critic_target.load_state_dict(self.critic.state_dict())

        # Optimizers
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=3e-4)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=3e-4)

        # Entropy temperature (learnable)
        self.log_alpha = torch.zeros(1, requires_grad=True, device=device)
        self.alpha_optimizer = optim.Adam([self.log_alpha], lr=3e-4)

        self.alpha = self.log_alpha.exp()
        self.target_entropy = -action_dim

        # Hyperparameters
        self.gamma = 0.99
        self.tau = 0.005

        # Freeze target critic
        for param in self.critic_target.parameters():
            param.requires_grad = False


    def select_action(self, state, evaluate = False):

        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            if evaluate:
                mean, _ = self.actor.forward(state)
                action = torch.tanh(mean)
            else: 
                action, _ = self.actor.sample_action(state)

        action = action.squeeze(0)

        return action.cpu().numpy()

    def update(self, replay_buffer, batch_size): 
        sample = replay_buffer.sample(batch_size)

        if sample is None:
            return None
        
        state, action, reward, next_state, done = sample
        state, action, next_state = torch.FloatTensor(state).to(self.device), torch.FloatTensor(action).to(self.device), torch.FloatTensor(next_state).to(self.device)
        reward  = torch.FloatTensor(reward).unsqueeze(1).to(self.device)
        done = torch.FloatTensor(done).unsqueeze(1).to(self.device)

        with torch.no_grad():
            next_action, next_log_prob = self.actor.sample_action(next_state)
            q1_target, q2_target = self.critic_target(next_state, next_action)
            q_target_min = torch.min(q1_target, q2_target)
            target_Q = reward + (1 - done) * self.gamma * (q_target_min - self.alpha * next_log_prob)
        
        q1, q2 = self.critic(state, action)
        critic_loss = F.mse_loss(q1, target_Q) + F.mse_loss(q2, target_Q)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        new_action, log_prob = self.actor.sample_action(state)
        log_prob = log_prob.detach()
        q1_new, q2_new = self.critic(state, new_action)
        q_new_min = torch.min(q1_new, q2_new)
        actor_loss = torch.mean(self.alpha * log_prob - q_new_min)

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        alpha_loss = - torch.mean(self.log_alpha * (log_prob + self.target_entropy).detach())
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()

        self.alpha = self.log_alpha.exp()

        # after critic, actor, alpha updates
        for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
            target_param.data.copy_(
                self.tau * param.data + (1 - self.tau) * target_param.data
            )

        return {
            "critic_loss": critic_loss.item(), 
            "actor_loss": actor_loss.item(),
            "alpha_loss": alpha_loss.item(),
            "alpha": self.alpha.item()
            }