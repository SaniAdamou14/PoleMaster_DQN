import time

import gymnasium as gym

from dqn_agent import DQNAgent


def main():

    env = gym.make(
        "CartPole-v1",
        render_mode="human"
    )

    agent = DQNAgent(
        env.observation_space.shape[0],
        env.action_space.n
    )

    agent.load(
        "models/polemaster_dqn.pt"
    )

    agent.epsilon = 0.0

    state, _ = env.reset()

    done = False

    total_reward = 0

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

        time.sleep(0.02)

    print(
        f"Reward: {total_reward}"
    )

    env.close()


if __name__ == "__main__":
    main()