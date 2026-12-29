"""Train every algorithm on several seeds, print a summary and plot the learning curves.

Finished runs are kept in outputs/comparison.json and skipped next time, so the script can be
interrupted and continued. Delete the file to start over.
"""

import contextlib
import io
import json
import math
import statistics
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import gymnasium as gym
import torch

from cartpole_ppo import actor_critic, ppo, reinforce
from cartpole_ppo.model import PolicyNetwork, ValueNetwork
from cartpole_ppo.plots import save_learning_curves, save_seed_panels

SEEDS = range(5)
WORKERS = 5  # training runs at the same time
ITERATIONS = 100
GAMES = 10  # per iteration
LEARNING_RATE = 0.01
GAMMA = 0.99
GAE_LAMBDA = 0.95
CRITIC_STEPS = 20
POLICY_STEPS = 10
CLIP_RANGE = 0.2
TEST_GAMES = 100
SOLVED_SCORE = 450  # average of the last SOLVED_WINDOW iterations
SOLVED_WINDOW = 5

OUTPUT_DIR = Path("outputs")
RESULTS_PATH = OUTPUT_DIR / "comparison.json"
ALGORITHMS = ["REINFORCE", "Actor-critic", "PPO", "PPO without clipping"]
COLORS = {
    "REINFORCE": "#257de0",
    "Actor-critic": "#f47230",
    "PPO": "#00b894",
}


def run(algorithm: str, seed: int) -> dict:
    """Train one network and test it on new games."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    env = gym.make("CartPole-v1")
    env.reset(seed=seed)
    policy = PolicyNetwork()
    policy_optimizer = torch.optim.Adam(policy.parameters(), lr=LEARNING_RATE)

    with contextlib.redirect_stdout(io.StringIO()):  # hide the progress of single runs
        if algorithm == "REINFORCE":
            scores = reinforce.train(env, policy, policy_optimizer, ITERATIONS, GAMES, GAMMA)
        else:
            critic = ValueNetwork()
            critic_optimizer = torch.optim.Adam(critic.parameters(), lr=LEARNING_RATE)
            networks = (env, policy, critic, policy_optimizer, critic_optimizer)
            if algorithm == "Actor-critic":
                scores = actor_critic.train(
                    *networks, ITERATIONS, GAMES, GAMMA, GAE_LAMBDA, CRITIC_STEPS
                )
            else:
                clip_range = CLIP_RANGE if algorithm == "PPO" else math.inf
                scores = ppo.train(
                    *networks,
                    ITERATIONS,
                    GAMES,
                    GAMMA,
                    GAE_LAMBDA,
                    clip_range,
                    POLICY_STEPS,
                    CRITIC_STEPS,
                )

    test = [reinforce.play_episode(env, policy).score for _ in range(TEST_GAMES)]
    env.close()
    return {
        "algorithm": algorithm,
        "seed": seed,
        "scores": scores,
        "test_score": statistics.mean(test),
    }


def games_to_solve(scores: list[float]) -> int | None:
    """Return after how many games the running average reached SOLVED_SCORE, or None."""
    for end in range(SOLVED_WINDOW, len(scores) + 1):
        if statistics.mean(scores[end - SOLVED_WINDOW : end]) >= SOLVED_SCORE:
            return end * GAMES
    return None


def print_summary(results: list[dict]) -> None:
    print(f"\nGames until the average score reached {SOLVED_SCORE}, and the final test:")
    for algorithm in ALGORITHMS:
        runs = [result for result in results if result["algorithm"] == algorithm]
        games = [games_to_solve(result["scores"]) for result in runs]
        test_score = statistics.mean(result["test_score"] for result in runs)
        if None in games:
            summary = "not every seed"
        else:
            error = statistics.stdev(games) / len(games) ** 0.5
            summary = f"{statistics.mean(games):.0f} +/- {error:.0f}"
        print(f"  {algorithm:<21} {summary:<15} test {test_score:5.1f}  per seed: {games}")


def main() -> None:
    results = json.loads(RESULTS_PATH.read_text()) if RESULTS_PATH.exists() else []
    done = {(result["algorithm"], result["seed"]) for result in results}
    todo = [(name, seed) for name in ALGORITHMS for seed in SEEDS if (name, seed) not in done]

    OUTPUT_DIR.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(run, name, seed) for name, seed in todo]
        for number, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            results.append(result)
            RESULTS_PATH.write_text(json.dumps(results))
            print(
                f"[{number}/{len(todo)}] {result['algorithm']}, seed {result['seed']}: "
                f"test {result['test_score']:.1f}",
                flush=True,
            )

    results.sort(key=lambda result: result["seed"])
    print_summary(results)
    curves = {
        name: [result["scores"] for result in results if result["algorithm"] == name]
        for name in ALGORITHMS
    }
    main_algorithms = ["REINFORCE", "Actor-critic", "PPO"]
    save_learning_curves(
        {name: curves[name] for name in main_algorithms},
        COLORS,
        GAMES,
        OUTPUT_DIR / "learning_curves.png",
    )
    save_seed_panels(
        {name: curves[name] for name in ["PPO without clipping", "PPO"]},
        GAMES,
        OUTPUT_DIR / "clipping.png",
    )
    print(f"Plots saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
