"""Numerical limits of Gaussian report inversion."""

import numpy as np
import pytest

from fusionbench import get_scenario


@pytest.mark.parametrize(
    "name, settings",
    [
        ("prior_shift", {"k": 1, "fit_prevalence": 1e-310, "test_prevalence": 0.5}),
        ("threshold_asymmetry", {"bias_shift": 1000}),
        ("class_specialist", {"specialist_strength": 1000}),
        ("class_specialist", {"generalist_strength": 1000}),
        ("high_dim_multiclass", {"separation": 1000}),
    ],
)
def test_zero_report_cannot_be_inverted_as_a_finite_log_ratio(name, settings):
    scenario = get_scenario(name, **settings)
    with pytest.raises(ValueError, match="underflow"):
        scenario.build(128, seed=1729)


@pytest.mark.parametrize(
    "name, settings",
    [
        ("prior_shift", {"k": 1, "test_prevalence": 0.5}),
        ("threshold_asymmetry", {"k": 2, "positive_prevalence": 0.5, "bias_shift": 0}),
        ("noisy_fit_labels", {"n_good": 1, "n_bad": 1}),
    ],
)
def test_positive_subnormal_channel_retains_its_odds(name, settings):
    # Equal prior and zero net bias. Only the first channel contributes.
    scenario = get_scenario(name, **settings)
    reports = np.full((2, len(scenario.model_ids()), 2), 0.5)
    tail = np.exp(-720.0)
    reports[:, 0] = [[tail, 1.0], [1.0, tail]]
    q = scenario.bayes_oracle(reports, {"split": "test"})
    np.testing.assert_allclose(q, reports[:, 0], rtol=1e-9, atol=0)


def test_noisy_labels_preserve_rare_mass_and_ignore_distractors():
    scenario = get_scenario("noisy_fit_labels", n_good=2, n_bad=1)
    reports = np.array([[[1e-30, 1.0], [1e-30, 1.0], [0.0, 1.0]]])
    q = scenario.bayes_oracle(reports, {"split": "test"})
    np.testing.assert_allclose(q, [[1e-60, 1.0]], rtol=1e-12, atol=0)
    reports[:, 0, 0] = 0.0
    with pytest.raises(ValueError, match="underflow"):
        scenario.bayes_oracle(reports, {"split": "fit"})


def test_zero_strength_specialists_require_no_log_ratios():
    scenario = get_scenario(
        "class_specialist",
        n_classes=3,
        k_generalists=1,
        generalist_strength=1,
        specialist_strength=0,
    )
    reports = np.array([[[0.6, 0.3, 0.1]] + [[1.0, 0.0, 0.0]] * 3])
    np.testing.assert_allclose(scenario.bayes_oracle(reports, {}), reports[:, 0])
