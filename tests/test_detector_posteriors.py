"""Regression cases for atoms of the recorded Gaussian detector law."""

import numpy as np
import pytest
from scipy.special import expit, logit
from scipy.stats import norm

from fusionbench import get_scenario


def reports(p):
    p = np.asarray(p)
    return np.stack((1 - p, p), axis=-1)[None]


def lower_log_odds(accuracy):
    s = norm.ppf(accuracy)
    boundary = logit(1e-6) / (2 * s)
    return norm.logcdf(boundary - s) - norm.logcdf(boundary + s)


@pytest.mark.parametrize("name", ["committee", "deadweight", "needle"])
def test_censored_report_can_reverse_a_committee_decision(name):
    kw = {"k": 3} if name == "committee" else {"n_good": 3, "n_bad": 0}
    scenario = get_scenario(name, accuracy=0.95, **kw)
    p = np.array([1e-6, 1 - 2e-6, 0.7])
    expected = expit(lower_log_odds(0.95) + logit(p[1:]).sum())
    assert expected < 0.5 < expit(logit(p).sum())
    q = scenario.bayes_oracle(reports(p), {})
    np.testing.assert_allclose(q[0], [1 - expected, expected], atol=1e-14, rtol=0)


def test_hard_veto_requires_the_correct_detector_strength():
    p = [1e-6, 1 - 2e-6, 0.72, 0.7, 0.7, 0.7]
    presence = expit(lower_log_odds(0.85) + logit(p[1:3]).sum())
    safe = expit(logit(p[3:]).sum())
    q = get_scenario("hardveto").bayes_oracle(reports(p), {})
    assert q[0, 1] == pytest.approx(presence * safe, abs=1e-14)
    assert q[0, 1] < 0.5 < expit(logit(p[:3]).sum()) * safe


@pytest.mark.parametrize(
    "name,prior",
    [
        ("hardrescue", 0.875),
        ("weakest_link", 0.0625),
        ("two_pathways", 0.4375),
        ("hardveto", 0.25),
        ("compound", 0.375),
    ],
)
def test_unweighted_censored_gate_equals_fair_prior_in_weighted_path(name, prior):
    ordinary = get_scenario(name)
    weighted = get_scenario(name, positive_prevalence=prior)
    x = reports([1e-6, 1 - 2e-6] + [0.7] * (len(ordinary.model_ids()) - 2))
    np.testing.assert_allclose(
        ordinary.bayes_oracle(x, {}), weighted.bayes_oracle(x, {}), atol=1e-14, rtol=0
    )


def test_parity_both_tail_limits_and_unequal_accuracies():
    x = reports([1e-6, 1 - 2e-6, 1 - 1e-6, 2e-6])
    for second in (None, 0.97):
        a = expit(lower_log_odds(0.92) + logit(1 - 2e-6))
        b = expit(-lower_log_odds(second or 0.92) + logit(2e-6))
        q = get_scenario("parity", second_accuracy=second).bayes_oracle(x, {})
        assert q[0, 1] == pytest.approx(a + b - 2 * a * b, abs=2e-14)


def test_selector_and_expert_have_distinct_censoring_laws():
    selector = expit(lower_log_odds(0.92))
    expert = expit(-lower_log_odds(0.90))
    q = get_scenario("gated_experts").bayes_oracle(reports([1e-6, 1 - 1e-6, 0.3]), {})
    assert q[0, 1] == pytest.approx((1 - selector) * expert + selector * 0.3, abs=1e-14)


def test_chance_selector_is_constant_and_does_not_change_expert_draws():
    data = get_scenario("gated_experts", acc_select=0.5).build(128, 1729)
    original = get_scenario("gated_experts").build(128, 1729)
    assert np.all(data.test_preds[:, 0] == 0.5)
    np.testing.assert_array_equal(data.test_preds[:, 1:], original.test_preds[:, 1:])
    np.testing.assert_array_equal(data.test_y, original.test_y)


def test_temperature_inversion_uses_both_channels_and_no_private_inputs():
    # These two upper scores collide if the negative channel is computed as 1-p.
    raw = np.array([[2e-6, 1 - 1e-6], [2e-6, 1 - 1.05e-6]])
    z = logit(raw) * np.array([0.5, 2.5])
    x = np.stack((expit(-z), expit(z)), axis=2)
    assert x[0, 1, 1] == x[1, 1, 1] and x[0, 1, 0] != x[1, 1, 0]
    q = get_scenario("miscalibration", k=2, accuracy=0.95).bayes_oracle(x, {})
    expected = expit(logit(raw[:, 0]) + [-lower_log_odds(0.95), logit(raw[1, 1])])
    np.testing.assert_allclose(q[:, 1], expected, rtol=0, atol=1e-10)
