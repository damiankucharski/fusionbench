"""Contracts, controls, exact oracles, and reference-v7 banks for standard-v7 scenarios."""

import numpy as np
import pytest
from scipy.special import expit, softmax

from fusionbench import (
    generate_dataset,
    get_scenario,
    load_reference_dataset,
)
from fusionbench.eval.runner import evaluate_dataset
from fusionbench.scenarios.class_specialist import ClassSpecialist
from fusionbench.scenarios.difficulty_correlation import DifficultyCorrelation
from fusionbench.scenarios.prior_shift import PriorShift
from fusionbench.scenarios.threshold_asymmetry import ThresholdAsymmetry
from fusionbench.transfer import load_preset

V7_NEW = (
    "threshold_asymmetry",
    "prior_shift",
    "class_specialist",
    "difficulty_correlation",
)


@pytest.mark.parametrize("scenario_id", V7_NEW)
def test_version_seven_appends_four_slots_and_bundles_reference_banks(scenario_id):
    v6 = load_preset("standard-v6")
    v7 = load_preset("standard-v7")
    assert len(v6["scenarios"]) == 30
    new = {key: {"seed_slot": idx} for idx, key in enumerate(V7_NEW, start=30)}
    assert v7 == {**v6, "scenarios": {**v6["scenarios"], **new}}
    assert load_preset("standard-v7") == v7

    live = generate_dataset(scenario_id, seed=1729, n_per_split=128)
    frozen = load_reference_dataset(scenario_id)
    assert frozen.meta["reference_bank"] == "reference-v7"
    for split in ("fit", "test"):
        np.testing.assert_array_equal(
            getattr(frozen, f"{split}_y"), getattr(live, f"{split}_y")
        )
        np.testing.assert_allclose(
            getattr(frozen, f"{split}_preds"),
            getattr(live, f"{split}_preds"),
            atol=3e-7,
        )
        np.testing.assert_allclose(
            getattr(frozen, f"{split}_oracle"),
            getattr(live, f"{split}_oracle"),
            atol=3e-7,
        )
        if "evaluation_groups" in live.meta:
            assert (
                frozen.meta["evaluation_groups"][split]
                == live.meta["evaluation_groups"][split]
            )


@pytest.mark.parametrize("scenario_id", V7_NEW)
def test_exact_bayes_oracle_is_calibrated_and_stationary_under_temperature(scenario_id):
    ds = generate_dataset(scenario_id, n_per_split=40_000, seed=314)
    oracle = ds.test_oracle
    assert oracle is not None
    np.testing.assert_allclose(oracle.sum(axis=1), 1.0, atol=1e-7)
    onehot = np.eye(ds.n_classes)[ds.test_y]
    resid = onehot - oracle
    # Exact Bayes score equations: E[Y - q*] = 0 and E[(Y - q*) * q*] = 0.
    assert np.abs(resid.mean(axis=0)).max() < 0.008
    assert np.abs((resid * oracle).mean(axis=0)).max() < 0.006
    brier_oracle = float(np.sum(resid**2, axis=1).mean())
    log_o = np.log(np.maximum(oracle, 1e-12))
    for scale in (0.85, 1.15):
        perturbed = softmax(scale * log_o, axis=1)
        brier_pert = float(np.sum((onehot - perturbed) ** 2, axis=1).mean())
        assert brier_pert > brier_oracle


def test_threshold_asymmetry_zero_bias_control_and_logit_recovery():
    neutral = ThresholdAsymmetry(bias_spread=0.0, bias_shift=0.0)
    ds_neutral = neutral.build(n_per_split=2000, seed=11)
    # With zero bias, every model shares identical prior_logit; oracle is sum of centered logits.
    safe = np.maximum(ds_neutral.test_preds, np.finfo(float).tiny)
    logits = np.log(safe[:, :, 1]) - np.log(safe[:, :, 0])
    expected = expit(
        neutral.prior_logit + np.sum(logits - neutral.prior_logit, axis=1)
    )
    np.testing.assert_allclose(ds_neutral.test_oracle[:, 1], expected, atol=1e-12)

    # Default asymmetric biases severely hurt simple averaging while stacking_logit recovers near-oracle.
    ds = generate_dataset("threshold_asymmetry", n_per_split=3000, seed=7)
    df = evaluate_dataset(ds, ["simple_average", "top_n", "stacking_logit"]).set_index(
        "method"
    )
    assert df.loc["stacking_logit", "test_brier"] < df.loc["top_n", "test_brier"] - 0.05
    assert (
        df.loc["stacking_logit", "test_brier"]
        < df.loc["simple_average", "test_brier"] - 0.05
    )
    assert df.loc["stacking_logit", "regret"] < 0.01


def test_prior_shift_moves_test_prevalence_while_keeping_conditional_likelihoods():
    ds = generate_dataset("prior_shift", n_per_split=8000, seed=19)
    assert abs(ds.fit_y.mean() - 0.50) < 0.025
    assert abs(ds.test_y.mean() - 0.10) < 0.015

    # Class-conditional positive log-odds mean is invariant across splits.
    fit_logits = np.log(np.maximum(ds.fit_preds[:, :, 1], 1e-12)) - np.log(
        np.maximum(ds.fit_preds[:, :, 0], 1e-12)
    )
    test_logits = np.log(np.maximum(ds.test_preds[:, :, 1], 1e-12)) - np.log(
        np.maximum(ds.test_preds[:, :, 0], 1e-12)
    )
    for label in (0, 1):
        assert abs(
            fit_logits[ds.fit_y == label].mean() - test_logits[ds.test_y == label].mean()
        ) < 0.10

    # Unadapted source-fitted combiners incur clear prior-mismatch regret on test.
    df = evaluate_dataset(ds, ["simple_average", "stacking_logit"]).set_index("method")
    assert df.loc["stacking_logit", "regret"] > 0.015
    # Stationary control collapses the shift.
    stat = generate_dataset("prior_shift", n_per_split=4000, seed=19, test_prevalence=0.50)
    df_stat = evaluate_dataset(stat, ["stacking_logit"]).set_index("method")
    assert df_stat.loc["stacking_logit", "regret"] < 0.005


def test_class_specialist_defeats_global_ranking_and_zero_control_ignores_specialists():
    null_sc = ClassSpecialist(specialist_strength=0.0)
    preds, _, latent = null_sc.sample(128, np.random.default_rng(5))
    oracle_base = null_sc.bayes_oracle(preds, latent)
    # Perturbing specialist columns must leave the zero-strength oracle unchanged.
    modified = preds.copy()
    modified[:, null_sc.k_generalists :, :] = 1.0 / null_sc.n_classes
    np.testing.assert_allclose(
        null_sc.bayes_oracle(modified, latent), oracle_base, atol=1e-12
    )

    # Default specialists are discarded by Top-N (keeps only the 2 generalists) yet captured by class-aware stacking.
    ds = generate_dataset("class_specialist", n_per_split=4000, seed=13)
    df = evaluate_dataset(
        ds, ["simple_average", "top_n", "caruana", "stacking_logit"]
    ).set_index("method")
    assert df.loc["top_n", "n_models_used"] == 2
    assert df.loc["caruana", "n_models_used"] == 2
    assert df.loc["stacking_logit", "test_brier"] < df.loc["top_n", "test_brier"] - 0.30
    assert (
        df.loc["stacking_logit", "test_brier"]
        < df.loc["simple_average", "test_brier"] - 0.40
    )


def test_difficulty_correlation_endpoints_and_nonlinear_separation():
    # Endpoint hard_fraction=0 matches pure independent Gaussian oracle.
    easy_only = DifficultyCorrelation(hard_fraction=0.0)
    preds, _, latent = easy_only.sample(256, np.random.default_rng(21))
    assert not np.any(latent["hard"])
    safe = np.maximum(preds, np.finfo(float).tiny)
    logits = np.log(safe[:, :, 1]) - np.log(safe[:, :, 0])
    np.testing.assert_allclose(
        easy_only.bayes_oracle(preds, latent)[:, 1],
        expit(logits.sum(axis=1)),
        atol=1e-10,
    )

    # Endpoint hard_fraction=1 matches pure equicorrelated Gaussian oracle.
    hard_only = DifficultyCorrelation(hard_fraction=1.0, hard_corr=0.8)
    preds_h, _, latent_h = hard_only.sample(256, np.random.default_rng(22))
    assert np.all(latent_h["hard"])
    safe_h = np.maximum(preds_h, np.finfo(float).tiny)
    logits_h = np.log(safe_h[:, :, 1]) - np.log(safe_h[:, :, 0])
    scale = 1.0 / (1.0 + (hard_only.k - 1) * hard_only.hard_corr)
    np.testing.assert_allclose(
        hard_only.bayes_oracle(preds_h, latent_h)[:, 1],
        expit(scale * logits_h.sum(axis=1)),
        atol=1e-10,
    )

    # Default mixture separates nonlinear GBDT from linear logit stacking.
    ds = generate_dataset("difficulty_correlation", n_per_split=6000, seed=7)
    assert "hard" in ds.meta["evaluation_groups"]["test"]
    df = evaluate_dataset(ds, ["stacking_logit", "stacking_gbdt"]).set_index("method")
    assert (
        df.loc["stacking_gbdt", "test_brier"]
        < df.loc["stacking_logit", "test_brier"] - 0.005
    )
    assert df.loc["stacking_logit", "regret"] > 0.025


@pytest.mark.parametrize(
    "cls,options",
    [
        (ThresholdAsymmetry, {"k": 1}),
        (ThresholdAsymmetry, {"k": True}),
        (ThresholdAsymmetry, {"accuracy": 0.5}),
        (ThresholdAsymmetry, {"positive_prevalence": 0.0}),
        (ThresholdAsymmetry, {"bias_spread": -0.1}),
        (ThresholdAsymmetry, {"bias_shift": np.nan}),
        (PriorShift, {"k": 0}),
        (PriorShift, {"accuracy": 1.0}),
        (PriorShift, {"fit_prevalence": 1.0}),
        (PriorShift, {"test_prevalence": -0.1}),
        (ClassSpecialist, {"n_classes": 2}),
        (ClassSpecialist, {"k_generalists": 0}),
        (ClassSpecialist, {"generalist_strength": -1.0}),
        (ClassSpecialist, {"specialist_strength": np.inf}),
        (DifficultyCorrelation, {"k": 1}),
        (DifficultyCorrelation, {"hard_fraction": 1.1}),
        (DifficultyCorrelation, {"easy_accuracy": 0.5}),
        (DifficultyCorrelation, {"hard_accuracy": 1.0}),
        (DifficultyCorrelation, {"hard_corr": 1.0}),
        (DifficultyCorrelation, {"hard_corr": -0.1}),
    ],
)
def test_invalid_constructor_knobs_raise_value_error(cls, options):
    with pytest.raises(ValueError, match=next(iter(options))):
        cls(**options)
