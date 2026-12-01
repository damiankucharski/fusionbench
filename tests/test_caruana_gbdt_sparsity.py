"""Tests for CaruanaSelection, StackingGBDT, and inference-time model sparsity tracking."""

import numpy as np
import pytest

from fusionbench import generate_dataset
from fusionbench.eval.runner import evaluate_dataset
from fusionbench.methods.averaging import CaruanaSelection
from fusionbench.methods.registry import CORE, FACTORIES
from fusionbench.methods.stacking import StackingGBDT


def test_caruana_and_stacking_gbdt_are_core_registered():
    assert "caruana" in FACTORIES and "caruana" in CORE
    assert "stacking_gbdt" in FACTORIES and "stacking_gbdt" in CORE
    assert CaruanaSelection.available()
    assert StackingGBDT.available()


def test_caruana_validation_and_one_step_matches_best_single():
    for kwargs in (
        {"n_steps": 0},
        {"n_steps": True},
        {"init_top_k": 0},
        {"metric": "unknown_metric"},
    ):
        with pytest.raises(ValueError):
            CaruanaSelection(**kwargs)

    ds = generate_dataset("deadweight", n_per_split=512, seed=4)
    caruana1 = CaruanaSelection(n_steps=1, metric="brier")
    caruana1.fit(ds.fit_preds, ds.fit_y, task=ds.task, n_classes=ds.n_classes)
    assert caruana1.n_selected_ == 1
    assert caruana1.n_models_used == 1
    assert caruana1.n_steps_used_ == 1
    assert np.isclose(caruana1.weights_.sum(), 1.0)


def test_caruana_is_sparse_on_needle_and_deterministic():
    ds = generate_dataset("needle", n_per_split=1500, seed=11)
    m1 = CaruanaSelection(n_steps=20, metric="brier")
    m2 = CaruanaSelection(n_steps=20, metric="brier")
    m1.fit(ds.fit_preds, ds.fit_y, task=ds.task, n_classes=ds.n_classes)
    m2.fit(ds.fit_preds, ds.fit_y, task=ds.task, n_classes=ds.n_classes)
    np.testing.assert_array_equal(m1.counts_, m2.counts_)
    np.testing.assert_array_equal(m1.predict(ds.test_preds), m2.predict(ds.test_preds))
    # Needle has 3 informative models and 97 noise models; greedy selection stays highly sparse.
    assert m1.n_models_used <= 6
    assert set(m1.selected_indices_) >= {0, 1, 2}


def test_stacking_gbdt_handles_single_class_and_missing_multiclass():
    rng = np.random.default_rng(7)
    x_bin = rng.dirichlet([1.0, 1.0], size=(24, 3))
    y_const = np.ones(24, dtype=np.int64)
    gbdt = StackingGBDT(max_iter=10)
    gbdt.fit(x_bin, y_const, task="binary", n_classes=2)
    out = gbdt.predict(x_bin)
    assert out.shape == (24, 2)
    np.testing.assert_allclose(out[:, 1], 1.0, atol=1e-9)

    # Multiclass with class 2 completely absent in fit split.
    x_mc = rng.dirichlet([1.0, 1.0, 1.0, 1.0], size=(40, 3))
    y_mc = np.array([0, 1, 3] * 13 + [0], dtype=np.int64)
    gbdt_mc = StackingGBDT(max_iter=15, seed=0)
    gbdt_mc.fit(x_mc, y_mc, task="multiclass", n_classes=4)
    p_mc = gbdt_mc.predict(x_mc)
    assert p_mc.shape == (40, 4)
    np.testing.assert_allclose(p_mc.sum(axis=1), 1.0, atol=1e-7)
    assert np.all(p_mc[:, 2] < 1e-6)


def test_stacking_gbdt_solves_parity():
    ds = generate_dataset("parity", n_per_split=4000, seed=3)
    df = evaluate_dataset(ds, ["stacking_logit", "stacking_gbdt"]).set_index("method")
    assert df.loc["stacking_gbdt", "test_brier"] < 0.15
    assert df.loc["stacking_logit", "test_brier"] > 0.45


def test_evaluate_dataset_reports_n_models_used_and_total():
    ds = generate_dataset("needle", n_per_split=1000, seed=9)
    methods = [
        "best_single",
        "top_5",
        "top_n",
        "caruana",
        "simple_average",
        "stacking_lr",
        "stacking_gbdt",
    ]
    df = evaluate_dataset(ds, methods).set_index("method")
    assert (df["n_models_total"] == 100).all()
    assert df.loc["oracle", "n_models_used"] == 100
    assert df.loc["best_single", "n_models_used"] == 1
    assert df.loc["top_5", "n_models_used"] == 5
    assert df.loc["top_n", "n_models_used"] == df.loc["top_n", "n_selected"]
    assert 1 <= df.loc["top_n", "n_models_used"] < 100
    assert df.loc["caruana", "n_models_used"] == df.loc["caruana", "n_selected"]
    assert 1 <= df.loc["caruana", "n_models_used"] < 100
    assert df.loc["simple_average", "n_models_used"] == 100
    assert df.loc["stacking_lr", "n_models_used"] == 100
    assert df.loc["stacking_gbdt", "n_models_used"] == 100
