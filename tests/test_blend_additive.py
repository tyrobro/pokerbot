import pytest

from agents.base import ActionType, PotFraction
from ml.exploit_signal import blend_additive, scalar_to_action, ml_distribution_to_exploit_signal


def test_neutral_read_no_longer_drags_an_aggressive_baseline_to_a_call():
    # the old interpolation turned a half-pot raise (0.5) into a call at full weight
    scalar = blend_additive(0.5, 0.0, 1.0)
    assert scalar == pytest.approx(0.5)
    action = scalar_to_action(scalar, bet_to_call=0)
    assert action.action_type == ActionType.RAISE and action.size == PotFraction.HALF


def test_zero_weight_returns_the_baseline():
    assert blend_additive(0.75, 1.0, 0.0) == pytest.approx(0.75)


def test_delta_pushes_the_baseline_in_its_own_direction_and_is_bounded():
    assert blend_additive(0.0, 0.4, 1.0) > 0.0
    assert blend_additive(0.0, -0.4, 1.0) < 0.0
    assert blend_additive(0.0, 50.0, 1.0) == pytest.approx(1.0)  # clipped


def test_a_fold_heavy_prediction_makes_the_agent_more_aggressive():
    delta, _ = ml_distribution_to_exploit_signal([0.9, 0.025, 0.025, 0.025, 0.025])
    assert blend_additive(0.0, delta, 1.0) > 0.0