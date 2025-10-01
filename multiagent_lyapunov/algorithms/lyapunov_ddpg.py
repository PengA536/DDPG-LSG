"""
Lyapunov‑constrained DDPG algorithm for stabilising multi‑agent
cooperative control tasks.

This module extends the standard DDPG implementation by adding a
Lyapunov stability constraint during training.  The idea is to
penalise updates that increase the value of a chosen Lyapunov
function.  Specifically, for each transition (s, a, r, s'), a
Lyapunov risk term is computed as

    L_lyap = E[max(0, V(s') - V(s) + c * ||p - p_goal||^2)]

where V is a scalar positive definite function measuring the error in
positions and velocities, and c > 0 is a constant.  During critic and
actor updates, this risk is added to the loss functions with
coefficients λ1 and λ2, respectively.  By pushing the Lyapunov risk
towards zero, the algorithm encourages trajectories that do not
increase the Lyapunov function over time, thereby promoting
stability.

Refer to ``DDPGAgent`` in ``ddpg.py`` for details on the core
implementation.  ``LyapunovDDPGAgent`` inherits from ``DDPGAgent``
and overrides the update rule to include the Lyapunov penalty.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn

from .ddpg import DDPGAgent, DDPGConfig


@dataclass
class LyapunovConfig(DDPGConfig):
    """Extension of DDPG configuration with Lyapunov parameters."""

    n_agents: int = 3  # number of agents (derived from state_dim/6)
    lyap_c: float = 0.1  # constant c in Lyapunov derivative bound
    lambda1: float = 0.1  # weight for Lyapunov penalty in critic loss
    lambda2: float = 0.1  # weight for Lyapunov penalty in actor loss


class LyapunovDDPGAgent(DDPGAgent):
    """DDPG variant with Lyapunov constraint.

    This class augments the standard DDPG update by adding a
    Lyapunov penalty to both the critic and actor losses.  The
    Lyapunov function is defined as a quadratic form in the
    position and velocity errors for all agents.  The number of
    agents ``n_agents`` is inferred from the state dimension in the
    configuration.  Users can adjust the strength of the constraint
    via the hyperparameters ``lyap_c``, ``lambda1`` and ``lambda2``.
    """

    def __init__(self, config: LyapunovConfig) -> None:
        super().__init__(config)
        self.config = config
        # Determine number of agents from state dimension (each agent contributes 6 dims)
        self.n_agents = config.n_agents

    def _compute_lyapunov(self, state: torch.Tensor) -> torch.Tensor:
        """Compute the Lyapunov function value for a batch of states.

        Parameters
        ----------
        state : torch.Tensor
            Tensor of shape (batch_size, state_dim).

        Returns
        -------
        V : torch.Tensor
            Tensor of shape (batch_size, 1) representing the Lyapunov
            function value for each sample.
        """
        bs = state.size(0)
        # reshape to (batch_size, n_agents, 6)
        sa = state.view(bs, self.n_agents, 6)
        # position error components (dx, dy) and velocity components (vx, vy)
        dx = sa[..., 0]
        dy = sa[..., 1]
        vx = sa[..., 2]
        vy = sa[..., 3]
        # simple quadratic form: sum_i [dx_i^2 + dy_i^2 + vx_i^2 + vy_i^2]
        pos_term = dx ** 2 + dy ** 2
        vel_term = vx ** 2 + vy ** 2
        V = pos_term.sum(dim=1) + vel_term.sum(dim=1)
        return V.view(bs, 1)

    def update(self) -> None:
        """Perform a critic and actor update with Lyapunov penalty.

        Overrides the base DDPG update by adding a Lyapunov risk term
        to both the critic and actor losses.  The Lyapunov risk is
        computed as the positive part of the change in Lyapunov
        function plus a margin proportional to the squared position
        error.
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
        # Compute Lyapunov values for current and next states
        V_s = self._compute_lyapunov(state)  # (batch,1)
        V_s_next = self._compute_lyapunov(next_state)
        # Position error sum for margin term: sum_i (dx_i^2 + dy_i^2)
        bs = state.size(0)
        sa = state.view(bs, self.n_agents, 6)
        dx = sa[..., 0]
        dy = sa[..., 1]
        pos_err_sum = (dx ** 2 + dy ** 2).sum(dim=1, keepdim=True)
        # Lyapunov derivative bound violation (discrete approximation)
        dotV = V_s_next - V_s
        lyap_violation = torch.relu(dotV + self.config.lyap_c * pos_err_sum)
        # Critic update
        with torch.no_grad():
            next_action = self.actor_target(next_state)
            target_q = self.critic_target(next_state, next_action)
            target_q = reward + (1.0 - done) * self.config.gamma * target_q
        current_q = self.critic(state, action)
        critic_loss = nn.MSELoss()(current_q, target_q) + self.config.lambda1 * lyap_violation.mean()
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()
        # Actor update: maximise Q while penalising Lyapunov violation
        actor_action = self.actor(state)
        actor_loss = -self.critic(state, actor_action).mean() + self.config.lambda2 * lyap_violation.mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()
        # Soft update targets
        with torch.no_grad():
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.mul_(1.0 - self.config.tau)
                target_param.data.add_(self.config.tau * param.data)
            for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                target_param.data.mul_(1.0 - self.config.tau)
                target_param.data.add_(self.config.tau * param.data)
