import gymnasium as gym
import numpy as np
import torch

from Replay_Buffer import ReplayBuffer
from Agent import SACAgent  

ENV_NAME = "Pendulum-v1"
NUM_EPISODES = 1_000
MAX_STEPS = 200
BATCH_SIZE = 256
BUFFER_SIZE = 1_000_000
WARMUP_STEPS = 1000

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

env = gym.make(ENV_NAME)

obs_space = env.observation_space
act_space = env.action_space

if isinstance(obs_space, gym.spaces.Box) and obs_space.shape is not None and len(obs_space.shape) > 0:
    state_dim = int(np.prod(obs_space.shape))
elif isinstance(obs_space, gym.spaces.Discrete):
    state_dim = int(obs_space.n)
else:
    raise ValueError(f"Unsupported observation space: {type(obs_space)}")

if isinstance(act_space, gym.spaces.Box):
    action_dim = int(np.prod(act_space.shape))
else:
    raise ValueError(
        f"SAC requires a continuous Box action space; got {type(act_space)}. "
        f'Use a continuous env like "Pendulum-v1", or a discrete algorithm for {type(act_space)}.'
    )

agent = SACAgent(state_dim, action_dim, DEVICE)
replay_buffer = ReplayBuffer(BUFFER_SIZE)

total_steps = 0

for episode in range(NUM_EPISODES):

    state, _ = env.reset()
    episode_reward: float = 0.0

    for step in range(MAX_STEPS):
        if total_steps < WARMUP_STEPS:
            action = env.action_space.sample()
        else:
            action = agent.select_action(state)

        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        replay_buffer.push(state, action, reward, next_state, done)

        state = next_state
        episode_reward += float(reward)
        total_steps += 1

        if len(replay_buffer) > BATCH_SIZE:
            agent.update(replay_buffer, BATCH_SIZE)

        if done:
            break

    print(f"Episode: {episode}, Reward: {episode_reward:.2f}")