"""Draw the figures that explain why each step from REINFORCE to PPO is needed.

The figures show real games of networks trained with PPO. Takes about a minute.
"""

import contextlib
import copy
import io
import statistics
from pathlib import Path

import gymnasium as gym
import torch
from PIL import Image, ImageDraw, ImageFont
from torch import nn
from torch.distributions import Categorical

from cartpole_ppo.actor_critic import rate_episode
from cartpole_ppo.model import PolicyNetwork, ValueNetwork
from cartpole_ppo.plots import save_critic_predictions, save_ratings
from cartpole_ppo.ppo import train
from cartpole_ppo.reinforce import Episode, discounted_returns, play_episode

SEED = 0
HALF_TRAINED = 12  # iterations: good enough for long games, but still losing
TRAINED = 40
GAMES = 10
GAMMA = 0.99
GAE_LAMBDA = 0.95
CRITIC_SEEDS = range(5)
CRITIC_EARLY = 5  # iterations
CRITIC_GAMES = 20  # per seed
LAST_STEPS = 100  # shorter games are skipped in the figure about the critic

GIF_STEPS = 300
STEPS_PER_FRAME = 2  # 50 steps per second are shown as 25 frames per second
PAUSE = 25  # frames shown after a lost game
FRAME_SIZE = (360, 240)

OUTPUT_DIR = Path("outputs")


class Trainer:
    """Networks with the settings of the final PPO version, trained in stages."""

    def __init__(self, seed: int) -> None:
        torch.manual_seed(seed)
        self.env = gym.make("CartPole-v1")
        self.env.reset(seed=seed)
        self.policy = PolicyNetwork()
        self.critic = ValueNetwork()
        self.policy_optimizer = torch.optim.Adam(self.policy.parameters(), lr=0.01)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=0.01)

    def train(self, iterations: int) -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            train(
                self.env,
                self.policy,
                self.critic,
                self.policy_optimizer,
                self.critic_optimizer,
                iterations=iterations,
                episodes_per_iteration=GAMES,
                gamma=GAMMA,
                gae_lambda=GAE_LAMBDA,
                clip_range=0.2,
                policy_steps=10,
                critic_steps=20,
            )

    def play(self, games: int) -> list[Episode]:
        return [play_episode(self.env, self.policy) for _ in range(games)]


def draw_lost_game(batch: list[Episode]) -> None:
    """Rate the actions of one lost game by its score, and by the rewards that followed."""
    lost = sorted((e for e in batch if e.terminated), key=lambda episode: episode.score)
    episode = lost[len(lost) // 2]  # a typical one, neither the shortest nor the longest

    average_score = statistics.mean(e.score for e in batch)
    average_return = torch.cat([discounted_returns(e.rewards, GAMMA) for e in batch]).mean()
    returns = discounted_returns(episode.rewards, GAMMA)
    print(f"Lost game: {episode.score:.0f} steps, batch average {average_score:.1f}")
    save_ratings(
        {
            "Before: score of the whole game": [episode.score - average_score] * len(returns),
            "After: rewards that follow, with gamma": (returns - average_return).tolist(),
        },
        OUTPUT_DIR / "why_gamma.png",
    )


@torch.no_grad()
def predictions_before_losing(trainer: Trainer) -> list[list[float]]:
    """Return the critic's predictions for the last steps of every long enough lost game."""
    return [
        trainer.critic(episode.observations[-LAST_STEPS:]).tolist()
        for episode in trainer.play(CRITIC_GAMES)
        if episode.terminated and len(episode.rewards) >= LAST_STEPS
    ]


def draw_critic() -> None:
    """Compare the critic's predictions with the truth, early in training and later."""
    early, later = [], []
    for seed in CRITIC_SEEDS:
        trainer = Trainer(seed)
        trainer.train(CRITIC_EARLY)
        early += predictions_before_losing(trainer)
        trainer.train(HALF_TRAINED - CRITIC_EARLY)
        later += predictions_before_losing(trainer)
    print(f"Critic: {len(early)} lost games early, {len(later)} later")
    save_critic_predictions(
        {
            f"After {CRITIC_EARLY * GAMES} games: the critic knows little": early,
            f"After {HALF_TRAINED * GAMES} games: it sees trouble coming": later,
        },
        returns=discounted_returns([1.0] * LAST_STEPS, GAMMA).tolist(),
        path=OUTPUT_DIR / "why_critic.png",
    )


def draw_perfect_game(episode: Episode, critic: nn.Module) -> None:
    """Rate a game stopped by the step limit as if it was lost, and with bootstrapping."""
    as_lost = copy.copy(episode)
    as_lost.terminated = True
    before, _ = rate_episode(as_lost, critic, GAMMA, GAE_LAMBDA)
    after, _ = rate_episode(episode, critic, GAMMA, GAE_LAMBDA)
    print(f"Perfect game: last rating {before[-1]:.1f} before, {after[-1]:.1f} after")
    save_ratings(
        {
            "Before: the step limit counts as a failure": before.tolist(),
            "After: the critic estimates the rest": after.tolist(),
        },
        OUTPUT_DIR / "why_bootstrapping.png",
    )


@torch.no_grad()
def film(policy: nn.Module, title: str) -> list[Image.Image]:
    """Play for GIF_STEPS steps, starting a new game after every lost one."""
    env = gym.make("CartPole-v1", render_mode="rgb_array")
    observation, _ = env.reset(seed=SEED)
    font = ImageFont.load_default(size=15)
    frames = []
    step = 0
    while len(frames) < GIF_STEPS // STEPS_PER_FRAME:
        action = Categorical(logits=policy(torch.as_tensor(observation))).sample().item()
        observation, _, terminated, _, _ = env.step(action)
        step += 1
        if step % STEPS_PER_FRAME == 0 or terminated:
            frame = Image.fromarray(env.render()).resize(FRAME_SIZE)
            draw = ImageDraw.Draw(frame)
            draw.text((12, 10), title, fill="#191919", font=font)
            status = f"lost after {step} steps" if terminated else f"step {step}"
            draw.text((12, 30), status, fill="#666666", font=font)
            frames += [frame] * (PAUSE if terminated else 1)
        if terminated:
            observation, _ = env.reset()
            step = 0
    env.close()
    return frames[: GIF_STEPS // STEPS_PER_FRAME]


def save_gif(left: list[Image.Image], right: list[Image.Image], path: Path) -> None:
    """Save two films side by side."""
    width, height = FRAME_SIZE
    frames = []
    for left_frame, right_frame in zip(left, right, strict=True):
        frame = Image.new("RGB", (2 * width + 10, height), "#e7e7e7")
        frame.paste(left_frame, (0, 0))
        frame.paste(right_frame, (width + 10, 0))
        frames.append(frame.quantize(colors=32))
    milliseconds = 20 * STEPS_PER_FRAME
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=milliseconds, loop=0)


def main() -> None:
    torch.set_num_threads(1)
    OUTPUT_DIR.mkdir(exist_ok=True)
    draw_critic()

    trainer = Trainer(SEED)
    untrained = copy.deepcopy(trainer.policy)
    trainer.train(HALF_TRAINED)
    draw_lost_game(trainer.play(GAMES))

    trainer.train(TRAINED - HALF_TRAINED)
    episode = trainer.play(1)[0]
    if episode.terminated:
        raise RuntimeError("Expected a perfect game from the trained network")
    draw_perfect_game(episode, trainer.critic)

    save_gif(
        film(untrained, "before training"),
        film(trainer.policy, "after training"),
        OUTPUT_DIR / "before_after.gif",
    )
    print(f"Figures saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
