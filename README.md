# Lyapunov‑Constrained Cooperative Control

This repository contains a reference implementation of the multi‑agent
cooperative motion control experiments described in the paper
“Decentralised Cooperative Motion Control with Lyapunov Stability
Guarantees via Deep Deterministic Policy Gradients”.  The goal of
these experiments is to evaluate how enforcing a Lyapunov stability
constraint during training affects the performance and robustness of
deep reinforcement learning algorithms for continuous multi‑agent
tasks.

The code is fully self‑contained and requires only standard Python
scientific libraries.  It provides:

* A custom Gym environment for simulating multiple agents in a 2‑D
  continuous space with randomly generated circular obstacles and
  goals (`multiagent_lyapunov/env.py`).
* A baseline Deep Deterministic Policy Gradient (DDPG) agent
  (`multiagent_lyapunov/algorithms/ddpg.py`).
* A Lyapunov‑constrained DDPG agent that augments the actor and
  critic losses with a Lyapunov stability penalty
  (`multiagent_lyapunov/algorithms/lyapunov_ddpg.py`).
* A training script (`multiagent_lyapunov/train.py`) that trains
  either agent on the environment, records metrics such as episode
  rewards, success rate, path length, energy consumption and control
  cost, and saves the results as JSON.

The project is designed to be easy to run and modify for your own
experiments.  It uses a centralised training scheme in which the
policy and value networks output actions for all agents given the
concatenated observations.

## Project Structure

```
.
├── multiagent_lyapunov/
│   ├── env.py                 # Custom multi‑agent environment
│   └── algorithms/
│       ├── ddpg.py            # Baseline DDPG implementation
│       └── lyapunov_ddpg.py   # DDPG with Lyapunov constraint
├── train.py                  # Training script for running experiments
├── README.md                 # This documentation
├── requirements.txt          # Python dependencies
└── results/                  # Saved metrics after training (created at runtime)

```

## Installation

1. Clone or download this repository.
2. Create a Python virtual environment (optional but recommended):

   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. Install the required packages:

   ```bash
   pip install -r requirements.txt
   ```

The default dependencies include `numpy`, `gym`, `torch` and
`matplotlib`.  GPU acceleration via CUDA is supported if PyTorch is
installed with CUDA support on your system.

## Running Experiments

To reproduce the experiments, run the training script with either the
baseline DDPG algorithm or the Lyapunov‑constrained variant.  The
main parameters you can customise are:

* `--algo`: either `ddpg` for the baseline or `lyapunov` for the
  constrained variant.
* `--episodes`: number of training episodes (defaults to 100).
* `--n_agents`: number of agents in the environment (defaults to 3).
* `--seed`: random seed for reproducibility.
* `--device`: `cpu` or `cuda` (if available) for computation.

Example usage:

```bash
# Train baseline DDPG with 3 agents for 100 episodes
python train.py --algo ddpg --episodes 100 --n_agents 3

# Train Lyapunov DDPG with 5 agents for 200 episodes on GPU
python train.py --algo lyapunov --episodes 200 --n_agents 5 --device cuda
```

During training the script prints progress every 10 episodes and,
upon completion, writes a JSON file into the `results/` directory
containing:

* `episode_rewards`: list of cumulative rewards per episode.
* `success_rate`: fraction of episodes in which all agents reached
  their goals within the maximum number of steps.
* `avg_path_length`: average path length per agent (successful
  episodes only).
* `avg_energy_consumption`: average control effort per agent.
* `avg_control_cost`: average control cost per agent (sum of
  absolute control commands).
* `avg_steps`: average number of steps taken in successful episodes.
* `training_time_sec`: total wall‑clock training time.

Trained actor and critic network weights are saved under the
`checkpoints/` directory for later evaluation or transfer learning.

## Visualisation

This repository does not implement a built‑in renderer; however, you
can record agent positions from the `info` dictionary returned by
`env.step()` and plot them using `matplotlib` to visualise
trajectories.  You can also modify the environment or training loop
to collect additional metrics as needed.

## Potential Issues

* **Runtime:** Training multiple agents can be computationally
  intensive, especially when running many episodes or using larger
  neural networks.  Adjust hyperparameters such as the number of
  episodes, batch size, or hidden layer sizes to suit your
  hardware.
* **Stability:** The Lyapunov penalty adds additional gradients to
  both the actor and critic losses.  Tuning the hyperparameters
  `lambda1`, `lambda2` and `lyap_c` in `LyapunovConfig` is
  important for balancing reward maximisation and stability.
* **Exploration:** Exploration is governed by a simple Gaussian noise
  process with a decaying standard deviation.  For complex tasks
  you may wish to implement more sophisticated exploration schemes.

## Citation

If you use this codebase or find it helpful in your research, please
consider citing the accompanying paper.  The code is provided under
the MIT License; see the `LICENSE` file for details.
