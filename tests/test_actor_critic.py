import pytest

from cartpole_ppo.actor_critic import generalized_advantages
from cartpole_ppo.reinforce import discounted_returns

REWARDS = [1.0] * 4
VALUES = [10.0, 12.0, 5.0, 2.0]  # the critic's predictions before every step


@pytest.mark.parametrize(
    ("gae_lambda", "expected"),
    [
        (0.0, [3.0, -6.0, -2.0, -1.0]),  # only the step's own surprise
        (0.5, [-0.625, -7.25, -2.5, -1.0]),
        (1.0, [-6.0, -9.0, -3.0, -1.0]),  # everything until the end of the game
    ],
)
def test_advantages(gae_lambda, expected):
    advantages = generalized_advantages(
        REWARDS, VALUES, final_value=0.0, gamma=1.0, gae_lambda=gae_lambda
    )
    assert advantages.tolist() == pytest.approx(expected)


def test_lambda_one_equals_return_minus_prediction():
    advantages = generalized_advantages(
        REWARDS, VALUES, final_value=7.0, gamma=0.9, gae_lambda=1.0
    )
    returns = discounted_returns(REWARDS, gamma=0.9, final_value=7.0).tolist()
    expected = [ret - value for ret, value in zip(returns, VALUES, strict=True)]
    assert advantages.tolist() == pytest.approx(expected)
