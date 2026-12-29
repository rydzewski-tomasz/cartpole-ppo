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
WHOLE_GAME = "REINFORCE, whole-game score"
NO_BOOTSTRAPPING = "Actor-critic without bootstrapping"
ALGORITHMS = [
    WHOLE_GAME,
    "REINFORCE",
    NO_BOOTSTRAPPING,
    "Actor-critic",
    "PPO without clipping",
    "PPO",
]
COLORS = {
    "REINFORCE": "#257de0",
    "Actor-critic": "#f47230",
    "PPO": "#00b894",
}
BEFORE_AFTER = {  # one figure per step: training without it and with it
    "gamma_training.png": [WHOLE_GAME, "REINFORCE"],
    "critic_training.png": ["REINFORCE", "Actor-critic"],
    "bootstrapping_training.png": [NO_BOOTSTRAPPING, "Actor-critic"],
    "clipping.png": ["PPO without clipping", "PPO"],
}


class RewardAtTheEnd(gym.Wrapper):
    """Pay all points in the last step, so with gamma=1 every action is rated by the whole game."""

    def reset(self, **kwargs):
        self.score = 0.0
        return self.env.reset(**kwargs)

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        self.score += float(reward)
        paid = self.score if terminated or truncated else 0.0
        return observation, paid, terminated, truncated, info


class LimitIsFailure(gym.Wrapper):
    """Report the step limit as a lost game, so the critic does not estimate the missing rewards."""

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        return observation, reward, terminated or truncated, False, info


def run(algorithm: str, seed: int) -> dict:
    """Train one network and test it on new games."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    env = gym.make("CartPole-v1")
    if algorithm == WHOLE_GAME:
        env = RewardAtTheEnd(env)
    elif algorithm == NO_BOOTSTRAPPING:
        env = LimitIsFailure(env)
    env.reset(seed=seed)
    policy = PolicyNetwork()
    policy_optimizer = torch.optim.Adam(policy.parameters(), lr=LEARNING_RATE)

    with contextlib.redirect_stdout(io.StringIO()):  # hide the progress of single runs
        if algorithm in (WHOLE_GAME, "REINFORCE"):
            gamma = 1.0 if algorithm == WHOLE_GAME else GAMMA
            scores = reinforce.train(env, policy, policy_optimizer, ITERATIONS, GAMES, gamma)
        else:
            critic = ValueNetwork()
            critic_optimizer = torch.optim.Adam(critic.parameters(), lr=LEARNING_RATE)
            networks = (env, policy, critic, policy_optimizer, critic_optimizer)
            if algorithm in (NO_BOOTSTRAPPING, "Actor-critic"):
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
        print(f"  {algorithm:<35} {summary:<15} test {test_score:5.1f}  per seed: {games}")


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
    for filename, names in BEFORE_AFTER.items():
        save_seed_panels({name: curves[name] for name in names}, GAMES, OUTPUT_DIR / filename)
    print(f"Plots saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
