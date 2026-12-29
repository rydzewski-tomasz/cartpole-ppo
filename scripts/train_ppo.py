"""Train the policy with PPO and test it on new games."""

import argparse
import statistics
import time

import gymnasium as gym
import torch

from cartpole_ppo.model import PolicyNetwork, ValueNetwork
from cartpole_ppo.ppo import train
from cartpole_ppo.reinforce import play_episode

ITERATIONS = 100
EPISODES_PER_ITERATION = 10
LEARNING_RATE = 0.01
GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP_RANGE = 0.2
POLICY_STEPS = 10
CRITIC_STEPS = 20
TEST_EPISODES = 100


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--clip-range", type=float, default=CLIP_RANGE)
    parser.add_argument("--policy-steps", type=int, default=POLICY_STEPS)
    args = parser.parse_args()

    torch.set_num_threads(1)  # the networks are too small to gain from more threads
    torch.manual_seed(args.seed)
    env = gym.make("CartPole-v1")
    env.reset(seed=args.seed)  # later resets without a seed continue the same random sequence

    policy = PolicyNetwork()
    critic = ValueNetwork()

    print(f"Training with seed {args.seed}, clip {args.clip_range}, {args.policy_steps} steps")
    start = time.perf_counter()
    train(
        env,
        policy,
        critic,
        policy_optimizer=torch.optim.Adam(policy.parameters(), lr=LEARNING_RATE),
        critic_optimizer=torch.optim.Adam(critic.parameters(), lr=LEARNING_RATE),
        iterations=ITERATIONS,
        episodes_per_iteration=EPISODES_PER_ITERATION,
        gamma=GAMMA,
        gae_lambda=GAE_LAMBDA,
        clip_range=args.clip_range,
        policy_steps=args.policy_steps,
        critic_steps=CRITIC_STEPS,
    )
    print(f"  finished in {time.perf_counter() - start:.0f} s")

    scores = [play_episode(env, policy).score for _ in range(TEST_EPISODES)]
    env.close()
    standard_error = statistics.stdev(scores) / TEST_EPISODES**0.5
    print(
        f"Test on {TEST_EPISODES} new games: {statistics.mean(scores):.1f} "
        f"+/- {standard_error:.1f}, worst {min(scores):.0f}, best {max(scores):.0f}"
    )


if __name__ == "__main__":
    main()
