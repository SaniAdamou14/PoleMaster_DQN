# PoleMaster DQN

Reinforcement learning agent that solves the [Gymnasium](https://gymnasium.farama.org/) `CartPole-v1` environment using a Deep Q-Network (DQN) implemented from scratch in PyTorch.

**Author:** Mahamane Sani Adamou Mahamane

## Overview

PoleMaster DQN trains an agent to balance a pole on a moving cart by learning a Q-value function through trial and error. The implementation includes:

- A policy network and a target network
- Experience replay buffer
- Epsilon-greedy exploration with decay
- Bellman target updates
- Adam optimization
- Model checkpointing (save/load)
- A random-agent baseline for comparison
- Training logs, reward curves, and evaluation reports

## Environment

**Environment:** `CartPole-v1`

| Observation | Description |
|---|---|
| 0 | Cart position |
| 1 | Cart velocity |
| 2 | Pole angle |
| 3 | Pole angular velocity |

| Action | Description |
|---|---|
| 0 | Push the cart left |
| 1 | Push the cart right |

The agent receives a reward of `+1` for every time step it stays upright, up to a maximum of 500 steps per episode.

## Results

Trained for **1,000 episodes**, reaching a best training reward of **500.0** (the maximum possible) with a final epsilon of **0.0100**.

| Metric | Random Agent | Trained DQN Agent |
|---|---|---|
| Mean reward | 18.85 | 233.75 |
| Min reward | 10 | 218 |
| Max reward | 40 | 267 |
| Std. deviation | 7.47 | 11.94 |

The trained agent achieves an average reward **~12.4x higher** than the random baseline.

![Reward curve](results/reward_curve.png)

More figures (training progress, evaluation, and the agent in action) are available in [screenshots/](screenshots/).

## Project structure

```
.
├── dqn_agent.py        # ReplayBuffer, DQN network, agent (act, train_step, save/load)
├── train_agent.py      # Trains the agent for 1,000 episodes and logs results
├── evaluate_agent.py   # Compares random vs. trained policy over 20 episodes each
├── watch_agent.py      # Renders the trained agent playing CartPole-v1
├── test_cartpole.py    # Sanity check for Gymnasium / PyTorch / CartPole-v1
├── test_render.py      # Sanity check for the graphical rendering window
├── models/              # Saved model weights (polemaster_dqn.pt)
├── results/             # Training log, evaluation results, summaries, reward curve
├── screenshots/         # Screenshots of training, evaluation, and the trained agent
└── requirements.txt
```

## Requirements

- Python 3.11
- pip
- A graphical desktop environment (for `watch_agent.py` / `test_render.py`)

## Installation

```powershell
# Create and activate a virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# Upgrade pip and install dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Usage

```powershell
# Train the agent (1,000 episodes)
python train_agent.py

# Evaluate the random baseline vs. the trained agent
python evaluate_agent.py

# Watch the trained agent play, rendered in a window
python watch_agent.py

# Sanity checks
python test_cartpole.py
python test_render.py
```

## Notes

- Reinforcement learning results vary between runs since the environment, exploration, and network initialization are stochastic.
- Running `train_agent.py` overwrites the existing model in `models/` and the logs in `results/`.
- No API key or external dataset is required.

## Report

A full write-up of the methodology and results is available in [`Mahamane_Sani_Adamou_Mahamane_TP3_PoleMaster_DQN_Report.pdf`](Mahamane_Sani_Adamou_Mahamane_TP3_PoleMaster_DQN_Report.pdf).
