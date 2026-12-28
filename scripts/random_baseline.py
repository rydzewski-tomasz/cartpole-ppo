"""Measure how well random actions do in CartPole: the score every trained agent has to beat."""

import statistics

import gymnasium as gym

SEED = 0
EPISODES = 1000


def play_random_episode(env: gym.Env) -> int:
    """Play one game with random actions and return its score (the number of steps)."""
    env.reset()
    score = 0
    done = False
    while not done:
        _, reward, terminated, truncated, _ = env.step(env.action_space.sample())
        score += int(reward)
        done = terminated or truncated
    return score


def main() -> None:
    env = gym.make("CartPole-v1")
    env.action_space.seed(SEED)
    env.reset(seed=SEED)  # later resets without a seed continue the same random sequence
    scores = [play_random_episode(env) for _ in range(EPISODES)]
    env.close()

    mean = statistics.mean(scores)
    spread = statistics.stdev(scores)
    standard_error = spread / EPISODES**0.5
    print(f"Random player, {EPISODES} games")
    print(f"  mean    {mean:.1f} +/- {standard_error:.1f} (standard error)")
    print(f"  spread  {spread:.1f} (standard deviation of single games)")
    print(f"  median  {statistics.median(scores):.0f}")
    print(f"  worst   {min(scores)}, best {max(scores)}")


if __name__ == "__main__":
    main()
