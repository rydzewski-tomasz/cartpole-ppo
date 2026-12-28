import pytest

from cartpole_ppo.reinforce import discounted_returns


def test_returns_with_discount():
    returns = discounted_returns([1.0] * 5, gamma=0.9)
    assert returns.tolist() == pytest.approx([4.0951, 3.439, 2.71, 1.9, 1.0])


def test_returns_without_discount_count_remaining_rewards():
    assert discounted_returns([1.0] * 5, gamma=1.0).tolist() == [5.0, 4.0, 3.0, 2.0, 1.0]


def test_returns_of_a_game_cut_off_by_the_step_limit():
    returns = discounted_returns([1.0] * 3, gamma=0.9, final_value=10.0)
    assert returns.tolist() == pytest.approx([10.0, 10.0, 10.0])
