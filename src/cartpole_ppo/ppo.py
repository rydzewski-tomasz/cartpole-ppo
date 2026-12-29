"""PPO (proximal policy optimization): several careful policy updates on the same games."""

import statistics

import gymnasium as gym
import torch
from torch import nn
from torch.distributions import Categorical

from cartpole_ppo.actor_critic import rate_episode, update_critic
from cartpole_ppo.reinforce import play_episode


def clipped_loss(
    log_probabilities: torch.Tensor,
    old_log_probabilities: torch.Tensor,
    advantages: torch.Tensor,
    clip_range: float,
) -> torch.Tensor:
    """Return the PPO loss of the policy.

    The ratio says how many times more likely an action is now than when the game was played.
    Once an action has moved by more than `clip_range` in the direction it asks for, its part of
    the loss is constant, so it stops pushing. An action that moved the wrong way is not clipped.
    """
    ratios = torch.exp(log_probabilities - old_log_probabilities)
    clipped_ratios = torch.clamp(ratios, 1 - clip_range, 1 + clip_range)
    return -torch.min(ratios * advantages, clipped_ratios * advantages).mean()


def update_policy(
    policy: nn.Module,
    optimizer: torch.optim.Optimizer,
    observations: torch.Tensor,
    actions: torch.Tensor,
    advantages: torch.Tensor,
    clip_range: float,
    steps: int,
) -> None:
    """Update the policy several times on the same games."""
    with torch.no_grad():  # the policy has not changed yet, so these are the odds from the games
        old_log_probabilities = Categorical(logits=policy(observations)).log_prob(actions)

    for _ in range(steps):
        log_probabilities = Categorical(logits=policy(observations)).log_prob(actions)
        loss = clipped_loss(log_probabilities, old_log_probabilities, advantages, clip_range)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def train(
    env: gym.Env,
    policy: nn.Module,
    critic: nn.Module,
    policy_optimizer: torch.optim.Optimizer,
    critic_optimizer: torch.optim.Optimizer,
    iterations: int,
    episodes_per_iteration: int,
    gamma: float,
    gae_lambda: float,
    clip_range: float,
    policy_steps: int,
    critic_steps: int,
) -> list[float]:
    """Alternate between playing and learning. Returns the average score of every iteration."""
    average_scores = []
    for iteration in range(1, iterations + 1):
        episodes = [play_episode(env, policy) for _ in range(episodes_per_iteration)]
        ratings = [rate_episode(episode, critic, gamma, gae_lambda) for episode in episodes]

        # One row per step, all games together.
        observations = torch.cat([episode.observations for episode in episodes])
        actions = torch.cat([episode.actions for episode in episodes])
        advantages = torch.cat([advantages for advantages, _ in ratings])
        returns = torch.cat([returns for _, returns in ratings])

        update_policy(
            policy, policy_optimizer, observations, actions, advantages, clip_range, policy_steps
        )
        update_critic(critic, critic_optimizer, observations, returns, critic_steps)

        average_scores.append(statistics.mean(episode.score for episode in episodes))
        if iteration == 1 or iteration % 10 == 0:
            print(f"  iteration {iteration:3d}/{iterations}  score {average_scores[-1]:.1f}")
    return average_scores
