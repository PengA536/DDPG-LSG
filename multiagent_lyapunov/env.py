"""
Multi-agent 2D continuous environment for cooperative motion control.

This environment models multiple agents navigating in a square area
with randomly placed circular obstacles. Each agent has a target (goal)
position and must reach it while avoiding collisions with obstacles
and other agents. The state consists of the relative position to the
goal, the current velocity, the distance to the nearest obstacle and
the distance to the nearest neighbour. The action for each agent is a
2‑D velocity vector applied at each time step.

The environment is designed to be simple enough for demonstration
purposes yet rich enough to reproduce the key elements of the
proposed Lyapunov‑constrained DDPG algorithm described in the
accompanying paper. It can be extended or modified to suit more
complex scenarios.

Key features:
* Continuous observation and action spaces.
* Support for an arbitrary number of agents and obstacles.
* Randomised initial positions, goals and obstacle locations with
  configurable safety margins.
* Reward formulation balancing goal tracking, control effort and
  collision avoidance penalties.

Note: This environment does not implement communication between
agents; instead all agent states are concatenated into a single state
vector. Centralised training with decentralised execution can be
approximated by training a single policy that outputs actions for all
agents based on the concatenated state.
"""

from __future__ import annotations

import numpy as np
import gym
from gym import spaces
from typing import List, Tuple, Dict, Any


class MultiAgentEnv(gym.Env):
    """A multi-agent environment for cooperative navigation.

    Agents live in a 2‑D square arena of size ``area_size``. Each agent
    has a circular body of radius ``agent_radius`` and a goal position.
    Obstacles are static circles with radius sampled from
    ``obstacle_radius_range``. Agents receive continuous velocity
    commands (actions) at each step and the environment updates their
    positions accordingly. Velocities are clipped to ``max_speed``.

    The observation for each agent consists of:
        * Delta position to its goal (2 components)
        * Current velocity (2 components)
        * Distance to the nearest obstacle (1 component)
        * Distance to the nearest neighbour agent (1 component)

    The environment returns a single flattened observation vector
    containing all agent observations concatenated in the order of
    agents. The reward is the sum of per-agent rewards defined by
    negative squared distance to the goal, negative squared control
    effort, and penalties for proximity to obstacles and other agents.

    Attributes
    ----------
    n_agents: int
        Number of agents in the environment.
    area_size: float
        Side length of the square arena.
    num_obstacles: int
        Number of circular obstacles.
    obstacle_radius_range: Tuple[float, float]
        Range of obstacle radii (min_radius, max_radius).
    max_steps: int
        Maximum number of time steps per episode.
    agent_radius: float
        Radius of each agent (for collision checking).
    max_speed: float
        Maximum allowed linear speed per time step.
    safe_margin: float
        Safety margin used in obstacle and neighbour penalties.
    goal_threshold: float
        Distance threshold to consider an agent has reached its goal.
    reward_weights: Tuple[float, float, float, float]
        Weights (alpha1, alpha2, alpha3, alpha4) for the reward terms.
    seed: int
        Random seed for reproducibility.
    """

    metadata = {"render.modes": ["human"]}

    def __init__(
        self,
        n_agents: int = 3,
        area_size: float = 100.0,
        num_obstacles: int = 5,
        max_steps: int = 300,
        obstacle_radius_range: Tuple[float, float] = (1.0, 3.0),
        agent_radius: float = 1.0,
        max_speed: float = 1.5,
        safe_margin: float = 5.0,
        goal_threshold: float = 2.0,
        reward_weights: Tuple[float, float, float, float] = (1.0, 0.01, 1.0, 1.0),
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.n_agents = n_agents
        self.area_size = area_size
        self.num_obstacles = num_obstacles
        self.obstacle_radius_range = obstacle_radius_range
        self.max_steps = max_steps
        self.agent_radius = agent_radius
        self.max_speed = max_speed
        self.safe_margin = safe_margin
        self.goal_threshold = goal_threshold
        self.alpha1, self.alpha2, self.alpha3, self.alpha4 = reward_weights
        self.seed_val = seed
        self.rng = np.random.default_rng(seed)

        # Observation space: for each agent we have 6 values: dx, dy, vx, vy, d_obs, d_nei
        obs_low = np.array(
            [-np.inf, -np.inf, -self.max_speed, -self.max_speed, 0.0, 0.0] * self.n_agents,
            dtype=np.float32,
        )
        obs_high = np.array(
            [np.inf, np.inf, self.max_speed, self.max_speed, self.area_size, self.area_size] * self.n_agents,
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(low=obs_low, high=obs_high, dtype=np.float32)
        # Action space: a 2D velocity per agent, clipped to max_speed
        action_low = np.array([-self.max_speed] * (2 * self.n_agents), dtype=np.float32)
        action_high = np.array([self.max_speed] * (2 * self.n_agents), dtype=np.float32)
        self.action_space = spaces.Box(low=action_low, high=action_high, dtype=np.float32)

        # Internal state variables
        self.agent_pos: np.ndarray  # (n_agents, 2)
        self.agent_vel: np.ndarray  # (n_agents, 2)
        self.agent_goals: np.ndarray  # (n_agents, 2)
        self.obstacles: List[Tuple[np.ndarray, float]]  # list of (center, radius)
        self.current_step: int
        # Metrics accumulation
        self.path_lengths: np.ndarray
        self.energy_consumption: np.ndarray
        self.control_cost: np.ndarray

        self.reset()

    def seed(self, seed: int | None = None) -> None:
        """Set the random seed for reproducibility."""
        self.seed_val = seed
        self.rng = np.random.default_rng(seed)

    def _sample_positions(self, n: int, radius: float) -> np.ndarray:
        """Sample ``n`` positions uniformly in the arena without collisions.

        Ensures that sampled positions are at least ``radius`` away from
        the borders of the arena.
        """
        positions = []
        attempts = 0
        while len(positions) < n and attempts < n * 50:
            attempts += 1
            pos = self.rng.uniform(radius, self.area_size - radius, size=2)
            # Check against existing positions and obstacles
            valid = True
            for p in positions:
                if np.linalg.norm(pos - p) < 2 * radius:
                    valid = False
                    break
            if valid:
                positions.append(pos)
        if len(positions) < n:
            raise RuntimeError("Failed to sample non-overlapping positions")
        return np.vstack(positions)

    def _sample_obstacles(self) -> List[Tuple[np.ndarray, float]]:
        """Sample obstacle centres and radii ensuring no overlap with agents.

        Obstacles are sampled randomly in the arena with radii drawn
        uniformly from ``obstacle_radius_range``. Obstacles must not
        overlap with each other or with agents' initial positions and
        goals.
        """
        obstacles: List[Tuple[np.ndarray, float]] = []
        attempts = 0
        while len(obstacles) < self.num_obstacles and attempts < self.num_obstacles * 50:
            attempts += 1
            radius = self.rng.uniform(*self.obstacle_radius_range)
            centre = self.rng.uniform(radius, self.area_size - radius, size=2)
            # Check against agents and goals
            valid = True
            for i in range(self.n_agents):
                if (
                    np.linalg.norm(centre - self.agent_pos[i])
                    <= radius + self.agent_radius + self.safe_margin
                    or np.linalg.norm(centre - self.agent_goals[i])
                    <= radius + self.agent_radius + self.safe_margin
                ):
                    valid = False
                    break
            # Check against other obstacles
            if valid:
                for (c, r) in obstacles:
                    if np.linalg.norm(centre - c) <= radius + r + self.safe_margin:
                        valid = False
                        break
            if valid:
                obstacles.append((centre, radius))
        return obstacles

    def _init_episode(self) -> None:
        """Initialise a new episode by sampling agents, goals and obstacles."""
        # Sample start positions
        self.agent_pos = self._sample_positions(self.n_agents, self.agent_radius + self.safe_margin)
        # Sample goal positions
        self.agent_goals = self._sample_positions(self.n_agents, self.agent_radius + self.safe_margin)
        # Ensure goals are not too close to start positions
        for i in range(self.n_agents):
            while np.linalg.norm(self.agent_goals[i] - self.agent_pos[i]) < self.area_size / 5:
                self.agent_goals[i] = self._sample_positions(1, self.agent_radius + self.safe_margin)[0]
        # Reset velocities
        self.agent_vel = np.zeros((self.n_agents, 2), dtype=np.float32)
        # Sample obstacles after positions and goals are set
        self.obstacles = self._sample_obstacles()
        # Reset counters
        self.current_step = 0
        # Metrics
        self.path_lengths = np.zeros(self.n_agents, dtype=np.float32)
        self.energy_consumption = np.zeros(self.n_agents, dtype=np.float32)
        self.control_cost = np.zeros(self.n_agents, dtype=np.float32)

    def reset(self) -> np.ndarray:
        """Reset environment to start a new episode.

        Returns
        -------
        observation : np.ndarray
            Flattened initial observation vector of shape
            ``(n_agents * 6,)``.
        """
        self._init_episode()
        return self._get_obs().astype(np.float32)

    def _get_obs(self) -> np.ndarray:
        """Compute the current observation vector for all agents."""
        obs_list: List[float] = []
        # Pre-compute distances between agents for efficiency
        pairwise_dist = np.zeros((self.n_agents, self.n_agents))
        for i in range(self.n_agents):
            for j in range(i + 1, self.n_agents):
                d = np.linalg.norm(self.agent_pos[i] - self.agent_pos[j])
                pairwise_dist[i, j] = d
                pairwise_dist[j, i] = d
        for i in range(self.n_agents):
            # Delta position to goal
            delta = self.agent_pos[i] - self.agent_goals[i]
            # Velocity
            vel = self.agent_vel[i]
            # Distance to nearest obstacle (signed distance)
            d_obs = np.inf
            for (centre, radius) in self.obstacles:
                dist = np.linalg.norm(self.agent_pos[i] - centre) - (radius + self.agent_radius)
                if dist < d_obs:
                    d_obs = dist
            # Distance to nearest neighbour
            d_nei = np.inf
            for j in range(self.n_agents):
                if j == i:
                    continue
                dist = pairwise_dist[i, j] - 2 * self.agent_radius
                if dist < d_nei:
                    d_nei = dist
            # Normalise obstacle and neighbour distances to be non-negative
            d_obs = max(0.0, d_obs)
            d_nei = max(0.0, d_nei)
            obs_list.extend([delta[0], delta[1], vel[0], vel[1], d_obs, d_nei])
        return np.array(obs_list, dtype=np.float32)

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """Perform a simulation step.

        Parameters
        ----------
        action : np.ndarray
            Flattened action vector of shape ``(n_agents * 2,)``. Each
            agent's action corresponds to a desired velocity (v_x, v_y)
            bounded by ``max_speed``.

        Returns
        -------
        next_obs : np.ndarray
            Flattened next observation vector.
        reward : float
            Sum of per-agent rewards.
        done : bool
            Whether the episode has terminated.
        info : dict
            Additional diagnostic information (metrics).
        """
        assert action.shape == (self.n_agents * 2,), (
            f"Expected action shape {(self.n_agents * 2,)}, got {action.shape}"
        )
        actions = action.reshape(self.n_agents, 2)
        # Clip actions to max speed
        speeds = np.linalg.norm(actions, axis=1, keepdims=True)
        np.divide(actions, np.maximum(speeds, 1.0), out=actions)  # normalise if >1
        actions = actions * np.minimum(speeds, self.max_speed)
        # Update positions and velocities
        prev_positions = self.agent_pos.copy()
        self.agent_vel = actions.astype(np.float32)
        self.agent_pos = self.agent_pos + self.agent_vel
        # Clip positions to arena bounds
        self.agent_pos = np.clip(self.agent_pos, self.agent_radius, self.area_size - self.agent_radius)
        # Update metrics
        self.path_lengths += np.linalg.norm(self.agent_pos - prev_positions, axis=1)
        self.energy_consumption += np.sum(actions ** 2, axis=1)
        self.control_cost += np.sum(np.abs(actions), axis=1)
        # Compute rewards and done flags
        done_flags = np.zeros(self.n_agents, dtype=bool)
        rewards = np.zeros(self.n_agents, dtype=np.float32)
        # Pre-compute distances to obstacles and neighbours after moving
        next_obs = self._get_obs()
        # Compute per-agent rewards and termination flags
        for i in range(self.n_agents):
            delta = self.agent_pos[i] - self.agent_goals[i]
            dist_to_goal_sq = np.dot(delta, delta)
            # Goal tracking cost
            r_pos = -self.alpha1 * dist_to_goal_sq
            # Control effort cost
            r_act = -self.alpha2 * np.dot(self.agent_vel[i], self.agent_vel[i])
            # Obstacle penalty
            d_obs = next_obs[i * 6 + 4]
            r_obs = -self.alpha3 * max(0.0, self.safe_margin - d_obs) ** 2
            # Neighbour penalty
            d_nei = next_obs[i * 6 + 5]
            r_nei = -self.alpha4 * max(0.0, self.safe_margin - d_nei) ** 2
            rewards[i] = r_pos + r_act + r_obs + r_nei
            if np.linalg.norm(delta) <= self.goal_threshold:
                done_flags[i] = True
        # Environment done if all agents reached their goals or max steps exceeded
        self.current_step += 1
        done = bool(np.all(done_flags) or self.current_step >= self.max_steps)
        # Aggregate reward
        reward_total = float(np.sum(rewards))
        info = {
            "per_agent_rewards": rewards,
            "per_agent_done": done_flags,
            "path_lengths": self.path_lengths.copy(),
            "energy_consumption": self.energy_consumption.copy(),
            "control_cost": self.control_cost.copy(),
            "steps": self.current_step,
        }
        return next_obs.astype(np.float32), reward_total, done, info

    def render(self, mode: str = "human") -> None:
        """Render the environment (not implemented).

        This environment does not include a graphical renderer. Users
        wishing to visualise agent trajectories can record positions
        from the info dictionary returned by :meth:`step` and plot
        them externally using matplotlib.
        """
        raise NotImplementedError("Rendering is not implemented.")

    def close(self) -> None:
        """Close the environment."""
        return