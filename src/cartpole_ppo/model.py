"""The network that plays CartPole."""

import torch
from torch import nn


class PolicyNetwork(nn.Module):
    """Decides how to push the cart (450 parameters by default).

    Input: float tensor of shape (batch, 4): cart position, cart velocity, pole angle,
    pole angular velocity.
    Output: tensor of shape (batch, 2) with one raw score (logit) per action: left, right.
    Softmax turns the scores into probabilities.
    """

    def __init__(self, hidden_size: int = 64) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(in_features=4, out_features=hidden_size),
            nn.ReLU(),
            nn.Linear(in_features=hidden_size, out_features=2),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.layers(observations)


class ValueNetwork(nn.Module):
    """The critic: predicts how much reward is still to come (385 parameters by default).

    Input: float tensor of shape (batch, 4), the same as for the policy.
    Output: tensor of shape (batch,) with one number per state.
    """

    def __init__(self, hidden_size: int = 64) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(in_features=4, out_features=hidden_size),
            nn.ReLU(),
            nn.Linear(in_features=hidden_size, out_features=1),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.layers(observations).squeeze(-1)  # (batch, 1) -> (batch,)
