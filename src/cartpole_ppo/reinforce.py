"""REINFORCE, the simplest policy gradient: play, rate the games, adjust the policy, repeat."""

import statistics
from dataclasses import dataclass

import gymnasium as gym
import torch
from torch import nn
from torch.distributions import Categorical


@dataclass
class Episode:
    """One finished game."""

    observations: torch.Tensor  # shape (steps, 4): what the policy saw in every step
    actions: torch.Tensor  # shape (steps,): what it did
    score: float  # sum of all rewards


@torch.no_grad()  # playing only; the gradients are computed later, in `update_policy`
def play_episode(env: gym.Env, policy: nn.Module) -> Episode:
    """Play one game, drawing every action from the probabilities given by the policy."""
    observations = []
    actions = []
    score = 0.0
    observation, _ = env.reset()
    done = False
    while not done:
        observation_tensor = torch.as_tensor(observation, dtype=torch.float32)
        action = Categorical(logits=policy(observation_tensor)).sample()
        observations.append(observation_tensor)
        actions.append(action)
        observation, reward, terminated, truncated, _ = env.step(action.item())
        score += float(reward)
        done = terminated or truncated
    return Episode(torch.stack(observations), torch.stack(actions), score)


def update_policy(
    policy: nn.Module, optimizer: torch.optim.Optimizer, episodes: list[Episode]
) -> None:
    """Make actions from better than average games more likely, and from worse ones less likely."""
    average_score = statistics.mean(episode.score for episode in episodes)

    # One row per step, all games together. Every step gets the rating of its whole game.
    observations = torch.cat([episode.observations for episode in episodes])
    actions = torch.cat([episode.actions for episode in episodes])
    ratings = torch.cat(
        [torch.full((len(e.actions),), e.score - average_score) for e in episodes]
    )

    log_probabilities = Categorical(logits=policy(observations)).log_prob(actions)
    loss = (-log_probabilities * ratings).mean()

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


def train(
    env: gym.Env,
    policy: nn.Module,
    optimizer: torch.optim.Optimizer,
    updates: int,
    episodes_per_update: int,
) -> list[float]:
    """Alternate between playing and learning. Returns the average score before every update."""
    average_scores = []
    for update in range(1, updates + 1):
        episodes = [play_episode(env, policy) for _ in range(episodes_per_update)]
        update_policy(policy, optimizer, episodes)

        average_scores.append(statistics.mean(episode.score for episode in episodes))
        if update == 1 or update % 10 == 0:
            print(f"  update {update:3d}/{updates}  average score {average_scores[-1]:.1f}")
    return average_scores
