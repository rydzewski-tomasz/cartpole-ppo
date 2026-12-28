"""Play one CartPole episode with random actions and print every step."""

import gymnasium as gym

SEED = 0
ACTION_NAMES = ["left", "right"]  # action 0 pushes the cart left, action 1 pushes it right


def main() -> None:
    env = gym.make("CartPole-v1")
    env.action_space.seed(SEED)  # makes the random actions repeatable
    observation, _ = env.reset(seed=SEED)  # makes the starting position repeatable

    print("step  action  cart pos  cart vel  pole angle  pole vel  reward")
    step = 0
    total_reward = 0.0
    done = False
    while not done:
        action = env.action_space.sample()
        observation, reward, terminated, truncated, _ = env.step(action)
        # terminated: the pole fell or the cart left the track; truncated: the 500-step limit.
        done = terminated or truncated

        step += 1
        total_reward += reward
        position, velocity, angle, angular_velocity = observation
        print(
            f"{step:4d}  {ACTION_NAMES[action]:<6}  {position:8.3f}  {velocity:8.3f}  "
            f"{angle:10.3f}  {angular_velocity:8.3f}  {reward:6.1f}"
        )

    print(f"Episode over: total reward {total_reward:.0f}")
    env.close()


if __name__ == "__main__":
    main()
