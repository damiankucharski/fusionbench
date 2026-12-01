"""Tests for standard-v8 overfitting/small-sample scenarios and sample_efficiency_sweep."""

import numpy as np
import pytest
from scipy.special import softmax

from fusionbench import generate_dataset, load_reference_dataset
from fusionbench.eval.runner import evaluate_dataset
from fusionbench.eval.sweep import sample_efficiency_sweep
from fusionbench.scenarios.high_dim_multiclass import HighDimMulticlass
from fusionbench.scenarios.noisy_fit_labels import NoisyFitLabels
from fusionbench.transfer import load_preset

V8_NEW = ("high_dim_multiclass", "noisy_fit_labels")


@pytest.mark.parametrize("scenario_id", V8_NEW)
def test_version_eight_appends_two_slots_and_bundles_reference_banks(scenario_id):
    v7 = load_preset("standard-v7")
    v8 = load_preset("standard-v8")
    assert len(v7["scenarios"]) == 34
    new = {key: {"seed_slot": idx} for idx, key in enumerate(V8_NEW, start=34)}
    assert v8 == {**v7, "scenarios": {**v7["scenarios"], **new}}
    assert load_preset("standard") == v8

    live = generate_dataset(scenario_id, seed=1729, n_per_split=128)
    frozen = load_reference_dataset(scenario_id)
    assert frozen.meta["reference_bank"] == "reference-v8"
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


@pytest.mark.parametrize("scenario_id", V8_NEW)
def test_v8_exact_bayes_oracles_are_calibrated_and_stationary(scenario_id):
    ds = generate_dataset(scenario_id, n_per_split=30_000, seed=271)
    for split in ("fit", "test"):
        oracle = getattr(ds, f"{split}_oracle")
        labels = getattr(ds, f"{split}_y")
        onehot = np.eye(ds.n_classes)[labels]
        resid = onehot - oracle
        assert np.abs(resid.mean(axis=0)).max() < 0.01
        assert np.abs((resid * oracle).mean(axis=0)).max() < 0.008
        b_opt = float(np.sum(resid**2, axis=1).mean())
        log_o = np.log(np.maximum(oracle, 1e-12))
        for scale in (0.85, 1.15):
            pert = softmax(scale * log_o, axis=1)
            assert float(np.sum((onehot - pert) ** 2, axis=1).mean()) > b_opt


def test_high_dim_multiclass_penalizes_dense_stacking_at_moderate_n():
    ds = generate_dataset("high_dim_multiclass", n_per_split=512, seed=7)
    df = evaluate_dataset(
        ds, ["simple_average", "top_n", "caruana", "stacking_lr", "stacking_logit"]
    ).set_index("method")
    # Sparse selection beats both uniform averaging and overparameterized dense stacking.
    assert df.loc["top_n", "test_brier"] < df.loc["simple_average", "test_brier"] - 0.15
    assert df.loc["top_n", "test_brier"] < df.loc["stacking_lr", "test_brier"] - 0.01
    assert df.loc["top_n", "test_brier"] < df.loc["stacking_logit", "test_brier"] - 0.01
    assert df.loc["stacking_lr", "fit_brier"] < 0.02


def test_noisy_fit_labels_corrupts_only_fit_split_and_resists_memorization():
    ds = generate_dataset("noisy_fit_labels", n_per_split=512, seed=7)
    # Fit oracle reflects 20% flip noise (high irreducible Brier), test oracle is clean.
    df = evaluate_dataset(ds, ["top_n", "stacking_gbdt"]).set_index("method")
    assert df.loc["oracle", "fit_brier"] > df.loc["oracle", "test_brier"] + 0.20
    # GBDT memorizes noisy fit rows (fit_brier well below fit oracle!).
    assert df.loc["stacking_gbdt", "fit_brier"] < df.loc["oracle", "fit_brier"] - 0.05


def test_sample_efficiency_sweep_returns_paired_multi_seed_curves():
    df = sample_efficiency_sweep(
        ["high_dim_multiclass", "noisy_fit_labels"],
        ["simple_average", "top_n", "stacking_lr"],
        fit_ns=(64, 256),
        test_n=512,
        seeds=(0, 1),
    )
    assert set(df["fit_n"]) == {64, 256}
    assert set(df["data_seed"]) == {0, 1}
    assert set(df["scenario_id"]) == {"high_dim_multiclass", "noisy_fit_labels"}
    assert "n_models_used" in df.columns
    assert (df["error"] == "").all()


@pytest.mark.parametrize(
    "cls,options",
    [
        (HighDimMulticlass, {"n_classes": 2}),
        (HighDimMulticlass, {"n_good": 0}),
        (HighDimMulticlass, {"n_bad": -1}),
        (HighDimMulticlass, {"separation": 0.0}),
        (HighDimMulticlass, {"corr": 1.0}),
        (HighDimMulticlass, {"noise_scale": -0.5}),
        (NoisyFitLabels, {"n_good": 0}),
        (NoisyFitLabels, {"n_bad": -1}),
        (NoisyFitLabels, {"accuracy": 0.5}),
        (NoisyFitLabels, {"fit_label_noise": 0.5}),
        (NoisyFitLabels, {"test_label_noise": -0.1}),
    ],
)
def test_v8_invalid_knobs_raise_value_error(cls, options):
    with pytest.raises(ValueError, match=next(iter(options))):
        cls(**options)
