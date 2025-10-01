"""
Implementation of the Deep Deterministic Policy Gradient (DDPG) algorithm
tailored for the cooperative multi‑agent environment defined in
``multiagent_lyapunov.env.MultiAgentEnv``.  This module implements a
standard actor–critic architecture with target networks and a replay
buffer.  It is designed for centralised training in which a single
policy outputs actions for all agents simultaneously.  Each agent
receives its portion of the action vector during interaction with the
environment.

The goal of DDPG is to learn a deterministic policy capable of
mapping high‑dimensional continuous observations to high‑dimensional
continuous actions.  The critic approximates the Q‑function
Q(s,a), while the actor learns the policy μ(s).  Target networks
provide a slowly moving reference for computing stable TD targets.

Usage:

```
import gym
from multiagent_lyapunov.env import MultiAgentEnv
from multiagent_lyapunov.algorithms.ddpg import DDPGAgent

env = MultiAgentEnv(n_agents=3)
agent = DDPGAgent(env.observation_space.shape[0], env.action_space.shape[0])

obs = env.reset()
for step in range(10000):
    action = agent.select_action(obs)
    next_obs, reward, done, info = env.step(action)
    agent.replay_buffer.add(obs, action, reward, next_obs, float(done))
    agent.update()
    obs = next_obs
    if done:
        obs = env.reset()
```

This implementation uses PyTorch for neural network modelling and
optimisation.  See the ``DDPGAgent`` class for configuration and
training details.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class ReplayBuffer:
    """Simple replay buffer for storing transitions.

    Stores tuples of (state, action, reward, next_state, done).  The
    buffer has a fixed maximum size; when full it discards the oldest
    entries.  Sampling returns random batches of transitions.
    """

    def __init__(self, state_dim: int, action_dim: int, max_size: int = 1_000_000) -> None:
        self.max_size = max_size
        self.ptr = 0
        self.size = 0
        self.state_buffer = np.zeros((max_size, state_dim), dtype=np.float32)
        self.action_buffer = np.zeros((max_size, action_dim), dtype=np.float32)
        self.reward_buffer = np.zeros((max_size, 1), dtype=np.float32)
        self.next_state_buffer = np.zeros((max_size, state_dim), dtype=np.float32)
        self.done_buffer = np.zeros((max_size, 1), dtype=np.float32)

    def add(self, state: np.ndarray, action: np.ndarray, reward: float, next_state: np.ndarray, done: float) -> None:
        index = self.ptr % self.max_size
        self.state_buffer[index] = state
        self.action_buffer[index] = action
        self.reward_buffer[index] = reward
        self.next_state_buffer[index] = next_state
        self.done_buffer[index] = done
        self.ptr += 1
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        indices = np.random.randint(0, self.size, size=batch_size)
        return (
            self.state_buffer[indices],
            self.action_buffer[indices],
            self.reward_buffer[indices],
            self.next_state_buffer[indices],
            self.done_buffer[indices],
        )


class Actor(nn.Module):
    """Simple feed‑forward actor network.

    Maps state observations to actions via a multi‑layer perceptron.
    The output layer uses a ``tanh`` activation scaled by the action
    limit to ensure actions lie within valid bounds.
    """

    def __init__(self, state_dim: int, action_dim: int, action_limit: float, hidden_dims: Tuple[int, int] = (256, 256)) -> None:
        super().__init__()
        self.action_limit = action_limit
        layers = []
        input_dim = state_dim
        for h in hidden_dims:
            layers.append(nn.Linear(input_dim, h))
            layers.append(nn.ReLU())
            input_dim = h
        layers.append(nn.Linear(input_dim, action_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        x = self.net(state)
        # Apply tanh and scale to action range
        return torch.tanh(x) * self.action_limit


class Critic(nn.Module):
    """Feed‑forward critic network.

    Takes concatenated state and action vectors and outputs a scalar Q value.
    Uses an MLP similar to the actor but with a single output neuron.
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dims: Tuple[int, int] = (256, 256)) -> None:
        super().__init__()
        input_dim = state_dim + action_dim
        layers = []
        for h in hidden_dims:
            layers.append(nn.Linear(input_dim, h))
            layers.append(nn.ReLU())
            input_dim = h
        layers.append(nn.Linear(input_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        x = torch.cat([state, action], dim=-1)
        return self.net(x)


@dataclass
class DDPGConfig:
    """Configuration parameters for the DDPG algorithm."""

    state_dim: int
    action_dim: int
    action_limit: float
    actor_hidden_dims: Tuple[int, int] = (256, 256)
    critic_hidden_dims: Tuple[int, int] = (256, 256)
    gamma: float = 0.99
    tau: float = 0.005
    actor_lr: float = 1e-4
    critic_lr: float = 1e-3
    buffer_size: int = 1_000_000
    batch_size: int = 256
    device: str = "cpu"


class DDPGAgent:
    """Deep Deterministic Policy Gradient agent implementation."""

    def __init__(self, config: DDPGConfig) -> None:
        self.config = config
        # Actor and critic networks
        self.actor = Actor(config.state_dim, config.action_dim, config.action_limit, config.actor_hidden_dims).to(config.device)
        self.critic = Critic(config.state_dim, config.action_dim, config.critic_hidden_dims).to(config.device)
        # Target networks
        self.actor_target = Actor(config.state_dim, config.action_dim, config.action_limit, config.actor_hidden_dims).to(config.device)
        self.critic_target = Critic(config.state_dim, config.action_dim, config.critic_hidden_dims).to(config.device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic_target.load_state_dict(self.critic.state_dict())
        # Optimisers
        self.actor_opt = optim.Adam(self.actor.parameters(), lr=config.actor_lr)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=config.critic_lr)
        # Replay buffer
        self.replay_buffer = ReplayBuffer(config.state_dim, config.action_dim, config.buffer_size)
        # Exploration noise parameters
        self.noise_std = 0.1
        self.noise_decay = 0.995
        self.min_noise_std = 0.01
        # Step counter for updates
        self.total_it = 0

    def select_action(self, state: np.ndarray, noise: bool = True) -> np.ndarray:
        """Select an action given the current state.

        Parameters
        ----------
        state : np.ndarray
            Current observation vector.
        noise : bool
            Whether to add exploration noise to the action.

        Returns
        -------
        action : np.ndarray
            Action vector with the same dimensionality as the action space.
        """
        state_tensor = torch.tensor(state, dtype=torch.float32, device=self.config.device).unsqueeze(0)
        self.actor.eval()
        with torch.no_grad():
            action = self.actor(state_tensor).cpu().numpy()[0]
        self.actor.train()
        if noise:
            noise_vec = np.random.normal(0.0, self.noise_std, size=action.shape)
            action = np.clip(action + noise_vec, -self.config.action_limit, self.config.action_limit)
            # Decay noise after each action selection
            self.noise_std = max(self.min_noise_std, self.noise_std * self.noise_decay)
        return action.astype(np.float32)

    def update(self) -> None:
        """Perform a single gradient update on the actor and critic networks.

        Skips the update if there are not enough samples in the replay
        buffer.  Follows the DDPG update rules using the critic TD
        target and the policy gradient for the actor.
        """
        if self.replay_buffer.size < self.config.batch_size:
            return
        self.total_it += 1
        state_batch, action_batch, reward_batch, next_state_batch, done_batch = self.replay_buffer.sample(self.config.batch_size)
        state = torch.tensor(state_batch, dtype=torch.float32, device=self.config.device)
        action = torch.tensor(action_batch, dtype=torch.float32, device=self.config.device)
        reward = torch.tensor(reward_batch, dtype=torch.float32, device=self.config.device)
        next_state = torch.tensor(next_state_batch, dtype=torch.float32, device=self.config.device)
        done = torch.tensor(done_batch, dtype=torch.float32, device=self.config.device)
        # Critic loss
        with torch.no_grad():
            next_action = self.actor_target(next_state)
            target_q = self.critic_target(next_state, next_action)
            target_q = reward + (1.0 - done) * self.config.gamma * target_q
        current_q = self.critic(state, action)
        critic_loss = nn.MSELoss()(current_q, target_q)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()
        # Actor loss (negative Q for gradient ascent)
        actor_action = self.actor(state)
        actor_loss = -self.critic(state, actor_action).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()
        # Soft update target networks
        with torch.no_grad():
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.mul_(1.0 - self.config.tau)
                target_param.data.add_(self.config.tau * param.data)
            for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                target_param.data.mul_(1.0 - self.config.tau)
                target_param.data.add_(self.config.tau * param.data)
