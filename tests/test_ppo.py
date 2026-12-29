import pytest
import torch

from cartpole_ppo.ppo import clipped_loss

OLD = torch.tensor([0.5, 0.5, 0.5, 0.5])  # chances of the actions when the game was played
NEW = torch.tensor([0.65, 0.55, 0.45, 0.65])
ADVANTAGES = torch.tensor([3.0, 2.0, -4.0, -4.0])


def test_loss_value():
    loss = clipped_loss(NEW.log(), OLD.log(), ADVANTAGES, clip_range=0.2)
    assert loss.item() == pytest.approx(0.75)


def test_only_an_action_that_got_what_it_wanted_stops_pushing():
    log_probabilities = NEW.log().requires_grad_()
    clipped_loss(log_probabilities, OLD.log(), ADVANTAGES, clip_range=0.2).backward()
    assert (log_probabilities.grad == 0).tolist() == [True, False, False, False]


def test_first_step_is_the_plain_policy_gradient():
    log_probabilities = OLD.log().requires_grad_()
    clipped_loss(log_probabilities, OLD.log(), ADVANTAGES, clip_range=0.2).backward()
    # The gradient of (-log_probabilities * advantages).mean()
    assert log_probabilities.grad.tolist() == pytest.approx((-ADVANTAGES / 4).tolist())
