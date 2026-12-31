"""Numerical boundaries of the OR/AND event-count prior."""

import numpy as np
import pytest

from fusionbench import get_scenario

COUNT_GATES = [("hardrescue", "n_detect"), ("weakest_link", "m")]


@pytest.mark.parametrize("name,axis", COUNT_GATES)
def test_implicit_rare_label_survives_rounding(name, axis):
    depth = 59  # 1 - 2**(-59) rounds to 1 in float64.
    gate = get_scenario(name, **{axis: depth}, rep=1, decisive_fraction=0)
    # Each detector gives probability p of an OR success or AND failure.
    # Remove count one and redistribute its prior mass among counts >= 2.
    p = 0.01
    none = (1 - p) ** depth
    one = depth * p * (1 - p) ** (depth - 1)
    many = (1 - none - one) * (2**depth - 1) / (2**depth - 1 - depth)
    report = p if name == "hardrescue" else 1 - p
    x = np.tile([1 - report, report], (1, depth, 1))
    opposite = int(name == "weakest_link")
    assert gate.bayes_oracle(x, {})[0, opposite] == pytest.approx(
        none / (none + many), abs=1e-12
    )
    assert np.isfinite(gate.build(n_per_split=2, seed=0).test_oracle).all()


@pytest.mark.parametrize("name,axis", COUNT_GATES)
def test_singleton_groups_after_fair_prior_underflow(name, axis):
    # Both 2**(-1100) and 1100 * 2**(-1100) underflow. Asking for a
    # mixture of only those groups should still sample both labels.
    depth = 1100
    gate = get_scenario(
        name, **{axis: depth}, rep=1, positive_prevalence=0.37, decisive_fraction=1
    )
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        _, y, meta = gate.sample(64, np.random.default_rng(42))
        assert set(y) == {0, 1}
        np.testing.assert_array_equal(meta["decisive"], y == (name == "hardrescue"))
        # With one bit distinguishing the groups and identical reports
        # on every bit, the class likelihood ratio is just p / (1 - p).
        p = np.array([0.2, 0.5, 0.8])
        x = np.repeat(np.column_stack((1 - p, p))[:, None, :], depth, axis=1)
        expected = 0.37 * p / (0.37 * p + 0.63 * (1 - p))
        np.testing.assert_allclose(
            gate.bayes_oracle(x, {})[:, 1], expected, atol=1e-10, rtol=0
        )


@pytest.mark.parametrize("name,axis", COUNT_GATES)
def test_zero_eligible_mass_needs_no_multiple_event_state(name, axis):
    opposite = int(name == "weakest_link")
    gate = get_scenario(
        name, **{axis: 1}, rep=1, positive_prevalence=opposite, decisive_fraction=0
    )
    sample = gate.build(n_per_split=8, seed=3)
    assert np.all(sample.test_y == opposite)
    assert np.all(sample.test_oracle[:, opposite] == 1)
