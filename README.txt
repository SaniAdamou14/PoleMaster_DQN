POLEMASTER DQN
Reinforcement Learning Agent for CartPole-v1

Author
Mahamane Sani Adamou Mahamane

PROJECT OVERVIEW

PoleMaster DQN is a reinforcement learning agent developed to solve the
Gymnasium CartPole-v1 environment. The agent uses a custom Deep Q-Network
implemented with PyTorch.

The DQN implementation includes:

- A policy neural network
- A target neural network
- Experience replay
- Epsilon-greedy exploration
- Bellman target updates
- Adam optimization
- Model saving and loading
- Random-agent baseline evaluation
- Training logs and visual results

ENVIRONMENT

Environment: CartPole-v1

Observation features:

1. Cart position
2. Cart velocity
3. Pole angle
4. Pole angular velocity

Available actions:

0. Push the cart to the left
1. Push the cart to the right

The agent receives a reward of +1 for every time step survived. An episode
can continue for a maximum of 500 steps.

PROJECT STRUCTURE

dqn_agent.py
    Defines the ReplayBuffer, DQN neural network, action-selection policy,
    training update, target-network synchronization, model saving, and
    model loading.

train_agent.py
    Trains PoleMaster DQN for 1,000 episodes, saves the final model,
    records training results, and generates the reward curve.

evaluate_agent.py
    Compares a random policy with the trained DQN over 20 episodes per
    policy and saves the evaluation statistics.

watch_agent.py
    Loads the trained model and displays the agent in the graphical
    CartPole-v1 environment.

test_cartpole.py
    Verifies that Gymnasium, PyTorch, and CartPole-v1 work correctly.

test_render.py
    Verifies that the CartPole graphical window works correctly.

models/
    Contains polemaster_dqn.pt, the trained PyTorch model.

results/
    Contains the training log, evaluation results, summaries, and reward
    curve.

screenshots/
    Contains screenshots demonstrating training, evaluation, the learning
    curve, and the trained agent.

SYSTEM REQUIREMENTS

- Windows 11 or another Python-compatible operating system
- Python 3.11
- pip
- A graphical desktop environment for watch_agent.py

INSTALLATION

1. Open PowerShell in the project directory.

2. Create a Python 3.11 virtual environment:

   py -3.11 -m venv .venv

3. Activate the environment:

   .\.venv\Scripts\Activate.ps1

4. Upgrade pip:

   python -m pip install --upgrade pip

5. Install the required libraries:

   python -m pip install -r requirements.txt

RUNNING THE PROJECT

Train the agent:

   python train_agent.py

Evaluate the random and trained agents:

   python evaluate_agent.py

Watch the trained agent:

   python watch_agent.py

Test the CartPole environment:

   python test_cartpole.py

Test graphical rendering:

   python test_render.py

RESULTS

Training episodes: 1,000
Best training reward: 500.0
Final epsilon: 0.0100

Saved evaluation results:

Random Agent
- Mean reward: 18.85
- Minimum reward: 10
- Maximum reward: 40
- Standard deviation: 7.47

Trained DQN Agent
- Mean reward: 233.75
- Minimum reward: 218
- Maximum reward: 267
- Standard deviation: 11.94

The trained agent achieved an average reward approximately 12.4 times
higher than the random baseline.

IMPORTANT NOTES

- Reinforcement learning results can vary between executions because the
  environment, exploration actions, and network initialization are
  stochastic.
- Running train_agent.py replaces the existing model and training results.
- The .venv directory should not be submitted because it can be recreated
  from requirements.txt.
- The project does not require an API key or an external dataset.
