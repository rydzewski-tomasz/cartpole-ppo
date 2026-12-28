"""Policy gradient with a critic: every action is compared with what was expected in its state."""

import statistics

import gymnasium as gym
import torch
from torch import nn
from torch.distributions import Categorical

from cartpole_ppo.reinforce import Episode, discounted_returns, play_episode


@torch.no_grad()  # the critic is only asked for a prediction here
def returns_with_bootstrap(episode: Episode, critic: nn.Module, gamma: float) -> torch.Tensor:
    """Return the discounted returns of one game.

    A game cut off by the step limit would have gone on, so the critic estimates the missing part.
    After a fall there is nothing more to get.
    """
    final_value = 0.0 if episode.terminated else critic(episode.final_observation).item()
    return discounted_returns(episode.rewards, gamma, final_value)


def update_policy(
    policy: nn.Module,
    optimizer: torch.optim.Optimizer,
    observations: torch.Tensor,
    actions: torch.Tensor,
    advantages: torch.Tensor,
) -> None:
    """Make actions with a positive advantage more likely, and with a negative one less likely."""
    log_probabilities = Categorical(logits=policy(observations)).log_prob(actions)
    loss = (-log_probabilities * advantages).mean()

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


def update_critic(
    critic: nn.Module,
    optimizer: torch.optim.Optimizer,
    observations: torch.Tensor,
    returns: torch.Tensor,
    steps: int,
) -> None:
    """Move the predictions towards the returns that really followed."""
    loss_fn = nn.MSELoss()  # mean squared error
    for _ in range(steps):
        loss = loss_fn(critic(observations), returns)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def train(
    env: gym.Env,
    policy: nn.Module,
    critic: nn.Module,
    policy_optimizer: torch.optim.Optimizer,
    critic_optimizer: torch.optim.Optimizer,
    updates: int,
    episodes_per_update: int,
    gamma: float,
    critic_steps: int,
) -> list[float]:
    """Alternate between playing and learning. Returns the average score before every update."""
    average_scores = []
    for update in range(1, updates + 1):
        episodes = [play_episode(env, policy) for _ in range(episodes_per_update)]

        # One row per step, all games together.
        observations = torch.cat([episode.observations for episode in episodes])
        actions = torch.cat([episode.actions for episode in episodes])
        returns = torch.cat([returns_with_bootstrap(e, critic, gamma) for e in episodes])
        with torch.no_grad():
            advantages = returns - critic(observations)  # better or worse than expected?

        update_policy(policy, policy_optimizer, observations, actions, advantages)
        update_critic(critic, critic_optimizer, observations, returns, critic_steps)

        average_scores.append(statistics.mean(episode.score for episode in episodes))
        if update == 1 or update % 10 == 0:
            print(f"  update {update:3d}/{updates}  average score {average_scores[-1]:.1f}")
    return average_scores
