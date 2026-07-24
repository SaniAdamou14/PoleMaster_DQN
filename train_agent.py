from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import pandas as pd

from dqn_agent import DQNAgent

EPISODES = 1000
TARGET_UPDATE = 10

MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")

MODELS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)


def moving_average(values, window=20):

    averages = []

    for i in range(len(values)):

        start = max(0, i - window + 1)

        averages.append(
            sum(values[start:i + 1])
            / len(values[start:i + 1])
        )

    return averages


def main():

    env = gym.make("CartPole-v1")

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    agent = DQNAgent(
        state_dim,
        action_dim
    )

    rewards = []

    best_reward = 0

    print("Training PoleMaster DQN...")
    print()

    for episode in range(EPISODES):

        state, _ = env.reset()

        total_reward = 0
        done = False

        while not done:

            action = agent.act(state)

            (
                next_state,
                reward,
                terminated,
                truncated,
                _
            ) = env.step(action)

            done = terminated or truncated

            agent.remember(
                state,
                action,
                reward,
                next_state,
                done
            )

            agent.train_step()

            state = next_state

            total_reward += reward

        agent.decay_epsilon()

        if episode % TARGET_UPDATE == 0:
            agent.update_target_network()

        rewards.append(total_reward)

        if total_reward > best_reward:

            best_reward = total_reward

            agent.save(
                MODELS_DIR /
                "polemaster_dqn.pt"
            )

        if (episode + 1) % 25 == 0:

            average = (
                sum(rewards[-25:])
                / len(rewards[-25:])
            )

            print(
                f"Episode {episode+1:3d}"
                f" | Avg Reward: {average:7.2f}"
                f" | Epsilon: {agent.epsilon:.3f}"
            )

    env.close()

    moving = moving_average(rewards)

    pd.DataFrame(
        {
            "episode": list(
                range(1, len(rewards)+1)
            ),
            "reward": rewards,
            "moving_average": moving,
        }
    ).to_csv(
        RESULTS_DIR /
        "training_log.csv",
        index=False
    )

    plt.figure(figsize=(10, 5))

    plt.plot(
        rewards,
        label="Reward"
    )

    plt.plot(
        moving,
        label="Moving Average"
    )

    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("PoleMaster DQN Training")

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR /
        "reward_curve.png"
    )

    plt.close()

    with open(
        RESULTS_DIR /
        "training_summary.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            f"Episodes: {EPISODES}\n"
        )
        file.write(
            f"Best reward: {best_reward}\n"
        )
        file.write(
            f"Final epsilon: {agent.epsilon:.4f}\n"
        )

    agent.save(
    MODELS_DIR /
    "polemaster_dqn.pt"
    )

    print()
    print("Training complete.")
    print(
        f"Best reward = {best_reward}"
    )


if __name__ == "__main__":
    main()