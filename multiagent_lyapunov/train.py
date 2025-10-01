"""
Training script for reproducing the experiments described in the
multi‑agent cooperative control paper.  This script trains either
the baseline DDPG agent or the Lyapunov‑constrained DDPG agent in
the custom multi‑agent environment and records relevant metrics.

Usage:
    python train.py --algo ddpg --episodes 100 --n_agents 3
    python train.py --algo lyapunov --episodes 100 --n_agents 3

The script reports training progress and outputs a JSON file
containing metrics such as episode rewards, success rate,
average path length, energy consumption, control cost, and total
training time.  It also stores the trained models under
``./checkpoints`` for later use.
"""

import argparse
import json
import os
import time
from typing import Dict, Any

import numpy as np
import torch

from multiagent_lyapunov.env import MultiAgentEnv
from multiagent_lyapunov.algorithms.ddpg import DDPGConfig, DDPGAgent
from multiagent_lyapunov.algorithms.lyapunov_ddpg import LyapunovConfig, LyapunovDDPGAgent


def train_agent(env: MultiAgentEnv, agent: DDPGAgent, num_episodes: int = 100) -> Dict[str, Any]:
    """Train the given agent in the environment for a number of episodes.

    Parameters
    ----------
    env : MultiAgentEnv
        The cooperative environment.
    agent : DDPGAgent
        Either a DDPGAgent or a LyapunovDDPGAgent.
    num_episodes : int
        Number of training episodes.

    Returns
    -------
    metrics : dict
        A dictionary containing episode rewards, success rate, average
        path length, average energy consumption, average control cost
        and training time.
    """
    episode_rewards = []
    successes = 0
    total_path = 0.0
    total_energy = 0.0
    total_control = 0.0
    total_steps = 0
    start_time = time.time()
    for ep in range(1, num_episodes + 1):
        obs = env.reset()
        done = False
        ep_reward = 0.0
        while not done:
            action = agent.select_action(obs)
            next_obs, reward, done, info = env.step(action)
            agent.replay_buffer.add(obs, action, reward, next_obs, float(done))
            agent.update()
            obs = next_obs
            ep_reward += reward
        episode_rewards.append(ep_reward)
        # Check if all agents reached goals
        if np.all(info["per_agent_done"]):
            successes += 1
            total_path += float(np.mean(info["path_lengths"]))
            total_energy += float(np.mean(info["energy_consumption"]))
            total_control += float(np.mean(info["control_cost"]))
            total_steps += info["steps"]
        # Print progress every 10 episodes
        if ep % 10 == 0:
            print(f"Episode {ep}/{num_episodes} — Reward: {ep_reward:.2f}")
    end_time = time.time()
    metrics: Dict[str, Any] = {
        "episode_rewards": episode_rewards,
        "success_rate": successes / num_episodes,
        "avg_path_length": (total_path / successes) if successes > 0 else None,
        "avg_energy_consumption": (total_energy / successes) if successes > 0 else None,
        "avg_control_cost": (total_control / successes) if successes > 0 else None,
        "avg_steps": (total_steps / successes) if successes > 0 else None,
        "training_time_sec": end_time - start_time,
    }
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DDPG or Lyapunov DDPG agents for cooperative control")
    parser.add_argument("--algo", choices=["ddpg", "lyapunov"], default="ddpg", help="Algorithm to train")
    parser.add_argument("--episodes", type=int, default=100, help="Number of training episodes")
    parser.add_argument("--n_agents", type=int, default=3, help="Number of agents in the environment")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu", help="Compute device")
    args = parser.parse_args()
    # Create environment
    env = MultiAgentEnv(n_agents=args.n_agents, seed=args.seed)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    action_limit = float(env.action_space.high[0])
    # Choose agent configuration
    if args.algo == "ddpg":
        config = DDPGConfig(state_dim=state_dim, action_dim=action_dim, action_limit=action_limit, device=args.device)
        agent = DDPGAgent(config)
    else:
        lyap_config = LyapunovConfig(state_dim=state_dim, action_dim=action_dim, action_limit=action_limit, device=args.device, n_agents=args.n_agents)
        agent = LyapunovDDPGAgent(lyap_config)
    # Fix random seeds for reproducibility
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    # Train agent
    metrics = train_agent(env, agent, num_episodes=args.episodes)
    # Create output directory
    os.makedirs("results", exist_ok=True)
    results_path = os.path.join("results", f"{args.algo}_n{args.n_agents}_episodes{args.episodes}.json")
    with open(results_path, "w") as f:
        json.dump(metrics, f, indent=2)
    # Save model checkpoints
    ckpt_dir = "checkpoints"
    os.makedirs(ckpt_dir, exist_ok=True)
    torch.save(agent.actor.state_dict(), os.path.join(ckpt_dir, f"actor_{args.algo}.pt"))
    torch.save(agent.critic.state_dict(), os.path.join(ckpt_dir, f"critic_{args.algo}.pt"))
    print(f"Training complete. Metrics saved to {results_path}.")


if __name__ == "__main__":
    main()