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
    rewards: list[float]  # what it got for it
    final_observation: torch.Tensor  # shape (4,): the state after the last step
    terminated: bool  # True: the pole fell or the cart left the track; False: the step limit

    @property
    def score(self) -> float:
        return sum(self.rewards)


@torch.no_grad()  # playing only; the gradients are computed later, in `update_policy`
def play_episode(env: gym.Env, policy: nn.Module) -> Episode:
    """Play one game, drawing every action from the probabilities given by the policy."""
    observations = []
    actions = []
    rewards = []
    observation, _ = env.reset()
    done = False
    while not done:
        observation_tensor = torch.as_tensor(observation, dtype=torch.float32)
        action = Categorical(logits=policy(observation_tensor)).sample()
        observations.append(observation_tensor)
        actions.append(action)
        observation, reward, terminated, truncated, _ = env.step(action.item())
        rewards.append(float(reward))
        done = terminated or truncated
    return Episode(
        observations=torch.stack(observations),
        actions=torch.stack(actions),
        rewards=rewards,
        final_observation=torch.as_tensor(observation, dtype=torch.float32),
        terminated=terminated,
    )


def discounted_returns(
    rewards: list[float], gamma: float, final_value: float = 0.0
) -> torch.Tensor:
    """For every step, sum the rewards from that step to the end of the game.

    A reward that comes k steps later is multiplied by gamma**k. Going backwards, every value
    is the step's own reward plus gamma times the value of the next step. `final_value` stands for
    the rewards that would have come after the last step, if the game was cut off.
    """
    returns = []
    value = final_value
    for reward in reversed(rewards):
        value = reward + gamma * value
        returns.append(value)
    returns.reverse()  # back to the order in which the game was played
    return torch.tensor(returns)


def update_policy(
    policy: nn.Module, optimizer: torch.optim.Optimizer, episodes: list[Episode], gamma: float
) -> None:
    """Make actions followed by more reward than average more likely, and the others less likely."""
    # One row per step, all games together.
    observations = torch.cat([episode.observations for episode in episodes])
    actions = torch.cat([episode.actions for episode in episodes])
    returns = torch.cat([discounted_returns(episode.rewards, gamma) for episode in episodes])
    ratings = returns - returns.mean()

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
    gamma: float,
) -> list[float]:
    """Alternate between playing and learning. Returns the average score before every update."""
    average_scores = []
    for update in range(1, updates + 1):
        episodes = [play_episode(env, policy) for _ in range(episodes_per_update)]
        update_policy(policy, optimizer, episodes, gamma)

        average_scores.append(statistics.mean(episode.score for episode in episodes))
        if update == 1 or update % 10 == 0:
            print(f"  update {update:3d}/{updates}  average score {average_scores[-1]:.1f}")
    return average_scores
