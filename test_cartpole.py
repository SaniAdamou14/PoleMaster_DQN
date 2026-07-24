import gymnasium as gym
import numpy as np
import torch


def main():
    print("Testing PoleMaster DQN environment...")
    print(f"Gymnasium version: {gym.__version__}")
    print(f"NumPy version: {np.__version__}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    env = gym.make("CartPole-v1")

    observation, info = env.reset(seed=42)

    print("\nEnvironment: CartPole-v1")
    print(f"Observation shape: {observation.shape}")
    print(f"Initial observation: {observation}")
    print(f"Action space: {env.action_space}")
    print(f"Observation space: {env.observation_space}")

    total_reward = 0.0
    steps = 0

    while True:
        action = env.action_space.sample()

        observation, reward, terminated, truncated, info = env.step(action)

        total_reward += reward
        steps += 1

        if terminated or truncated:
            break

    env.close()

    print("\nRandom-agent test completed.")
    print(f"Episode steps: {steps}")
    print(f"Total reward: {total_reward}")

    if observation.shape == (4,) and env.action_space.n == 2:
        print("SUCCESS: CartPole-v1 is working correctly.")
    else:
        print("ERROR: Unexpected environment configuration.")


if __name__ == "__main__":
    main()