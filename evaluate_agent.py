from pathlib import Path

import gymnasium as gym
import pandas as pd
import torch
import numpy as np

from dqn_agent import DQNAgent


MODEL_PATH = Path("models/polemaster_dqn.pt")


def evaluate_random_agent(
    env,
    episodes=20
):

    rewards = []

    for _ in range(episodes):

        state, _ = env.reset()

        total_reward = 0
        done = False

        while not done:

            action = env.action_space.sample()

            (
                state,
                reward,
                terminated,
                truncated,
                _
            ) = env.step(action)

            done = (
                terminated
                or truncated
            )

            total_reward += reward

        rewards.append(total_reward)

    return rewards


def evaluate_dqn_agent(
    env,
    episodes=20
):

    agent = DQNAgent(
        env.observation_space.shape[0],
        env.action_space.n
    )

    agent.load(MODEL_PATH)

    agent.epsilon = 0.0

    rewards = []

    for _ in range(episodes):

        state, _ = env.reset()

        total_reward = 0
        done = False

        while not done:

            action = agent.act(state)

            (
                state,
                reward,
                terminated,
                truncated,
                _
            ) = env.step(action)

            done = (
                terminated
                or truncated
            )

            total_reward += reward

        rewards.append(total_reward)

    return rewards


def summarize(values):

    return {
        "mean": np.mean(values),
        "min": np.min(values),
        "max": np.max(values),
        "std": np.std(values),
    }


def main():

    env = gym.make("CartPole-v1")

    random_rewards = evaluate_random_agent(env)

    trained_rewards = evaluate_dqn_agent(env)

    env.close()

    random_stats = summarize(
        random_rewards
    )

    trained_stats = summarize(
        trained_rewards
    )

    print("\nRANDOM AGENT")
    print(random_stats)

    print("\nTRAINED DQN")
    print(trained_stats)

    results = pd.DataFrame(
        {
            "random_reward":
                pd.Series(
                    random_rewards
                ),
            "trained_reward":
                pd.Series(
                    trained_rewards
                ),
        }
    )

    results.to_csv(
        "results/evaluation_results.csv",
        index=False
    )

    with open(
        "results/evaluation_summary.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "Random Agent\n"
        )

        file.write(
            f"{random_stats}\n\n"
        )

        file.write(
            "Trained DQN\n"
        )

        file.write(
            f"{trained_stats}\n"
        )

    print(
        "\nSaved evaluation_results.csv"
    )


if __name__ == "__main__":
    main()