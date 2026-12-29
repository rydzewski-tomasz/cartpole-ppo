"""Policy gradient with a critic: every action is compared with what was expected in its state."""

import statistics

import gymnasium as gym
import torch
from torch import nn
from torch.distributions import Categorical

from cartpole_ppo.reinforce import Episode, discounted_returns, play_episode


def generalized_advantages(
    rewards: list[float],
    values: list[float],
    final_value: float,
    gamma: float,
    gae_lambda: float,
) -> torch.Tensor:
    """Rate every action of one game (GAE, generalized advantage estimation).

    `values` are the critic's predictions before every step. The surprise of a step tells whether
    things look better after it than the critic expected. The advantage is the step's own surprise
    plus the later ones, multiplied by gamma * gae_lambda for every step of distance:
    - gae_lambda=0: only the step's own surprise, which relies on the critic,
    - gae_lambda=1: all of them, which equals the discounted return minus the prediction.
    """
    advantages = []
    advantage = 0.0
    next_value = final_value
    for reward, value in zip(reversed(rewards), reversed(values), strict=True):
        surprise = reward + gamma * next_value - value
        advantage = surprise + gamma * gae_lambda * advantage
        advantages.append(advantage)
        next_value = value
    advantages.reverse()  # back to the order in which the game was played
    return torch.tensor(advantages)


@torch.no_grad()  # the critic is only asked for predictions here
def rate_episode(
    episode: Episode, critic: nn.Module, gamma: float, gae_lambda: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (advantages, returns) of one game: the first teach the policy, the second the critic.

    A game cut off by the step limit would have gone on, so the critic estimates the missing part.
    After a fall there is nothing more to get.
    """
    values = critic(episode.observations).tolist()
    final_value = 0.0 if episode.terminated else critic(episode.final_observation).item()
    advantages = generalized_advantages(episode.rewards, values, final_value, gamma, gae_lambda)
    returns = discounted_returns(episode.rewards, gamma, final_value)
    return advantages, returns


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
    gae_lambda: float,
    critic_steps: int,
) -> list[float]:
    """Alternate between playing and learning. Returns the average score before every update."""
    average_scores = []
    for update in range(1, updates + 1):
        episodes = [play_episode(env, policy) for _ in range(episodes_per_update)]
        ratings = [rate_episode(episode, critic, gamma, gae_lambda) for episode in episodes]

        # One row per step, all games together.
        observations = torch.cat([episode.observations for episode in episodes])
        actions = torch.cat([episode.actions for episode in episodes])
        advantages = torch.cat([advantages for advantages, _ in ratings])
        returns = torch.cat([returns for _, returns in ratings])

        update_policy(policy, policy_optimizer, observations, actions, advantages)
        update_critic(critic, critic_optimizer, observations, returns, critic_steps)

        average_scores.append(statistics.mean(episode.score for episode in episodes))
        if update == 1 or update % 10 == 0:
            print(f"  update {update:3d}/{updates}  average score {average_scores[-1]:.1f}")
    return average_scores
