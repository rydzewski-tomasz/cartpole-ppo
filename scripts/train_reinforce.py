"""Train the policy network with REINFORCE and test it on new games."""

import argparse
import statistics
import time

import gymnasium as gym
import torch

from cartpole_ppo.model import PolicyNetwork
from cartpole_ppo.reinforce import play_episode, train

UPDATES = 100
EPISODES_PER_UPDATE = 10
LEARNING_RATE = 0.01
GAMMA = 0.99
TEST_EPISODES = 100


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gamma", type=float, default=GAMMA)
    args = parser.parse_args()

    torch.set_num_threads(1)  # the network is too small to gain from more threads
    torch.manual_seed(args.seed)
    env = gym.make("CartPole-v1")
    env.reset(seed=args.seed)  # later resets without a seed continue the same random sequence

    policy = PolicyNetwork()
    optimizer = torch.optim.Adam(policy.parameters(), lr=LEARNING_RATE)

    print(f"Training with seed {args.seed}, gamma {args.gamma}")
    start = time.perf_counter()
    train(env, policy, optimizer, UPDATES, EPISODES_PER_UPDATE, args.gamma)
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
