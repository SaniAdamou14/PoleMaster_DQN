import time
import gymnasium as gym


def main():
    env = gym.make("CartPole-v1", render_mode="human")
    observation, info = env.reset(seed=42)

    for _ in range(200):
        action = env.action_space.sample()

        observation, reward, terminated, truncated, info = env.step(action)

        time.sleep(0.02)

        if terminated or truncated:
            observation, info = env.reset()

    env.close()
    print("SUCCESS: The CartPole rendering window worked correctly.")


if __name__ == "__main__":
    main()