import torch
import torch.nn as nn
import torch.nn.functional as F

class Actor (nn.Module):
  def __init__(self, state_dim, action_dim):
    super().__init__()
    # size of input sample state_dim & size of output sample 256
    self.fc1 = nn.Linear(state_dim, 256)
    self.fc2 = nn.Linear(256, 256)

    self.mean = nn.Linear (256, action_dim)
    self.log_std = nn.Linear(256, action_dim)

  def forward (self, state):
    x = F.relu(self.fc1(state))
    x = F.relu(self.fc2(x))

    mean = self.mean(x)
    log_std = self.log_std(x)
    log_std = torch.clamp(log_std, -20, 2)

    return mean, log_std

  def sample_action(self, state):

    mean, log_std = self.forward(state)

    std = log_std.exp()

    normal = torch.distributions.Normal(mean, std)

    z = normal.rsample()

    action = torch.tanh(z)

    log_prob = normal.log_prob(z) - torch.log(1 - action.pow(2) + 1e-7)

    log_prob = log_prob.sum(-1, keepdim=True)

    return action, log_prob