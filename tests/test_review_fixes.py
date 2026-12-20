"""Regression tests for FusionBench implementation review findings F1-F7."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from fusionbench import evaluate_dataset, generate_dataset, get_scenario
from fusionbench.eval.degrade import degrade_fit
from fusionbench.eval.metrics import expected_excess_brier
from fusionbench.eval.report import regret_matrix, winners
from fusionbench.eval.sweep import reliability_sweep, save_sweep, sweep_table
from fusionbench.interventions import paired_pool_sizes
from fusionbench.methods.okapi import OkapiIslandsMethod
from fusionbench.methods.registry import FACTORIES


def test_f1_label_noise_uses_independent_reproducible_streams():
    bank = generate_dataset("threshold_asymmetry", n_per_split=10000, seed=0)
    noisy_a = degrade_fit(bank, fit_n=10000, label_noise=0.15, seed=0)
    noisy_b = degrade_fit(bank, fit_n=10000, label_noise=0.15, seed=0)

    # Same seed for generation and degradation must not erase the positive class.
    assert 2000 < int(noisy_a.fit_y.sum()) < 3100
    assert np.array_equal(noisy_a.fit_y, noisy_b.fit_y)
    assert np.array_equal(noisy_a.fit_preds, noisy_b.fit_preds)
    assert np.array_equal(noisy_a.test_y, bank.test_y)
    assert np.array_equal(noisy_a.test_preds, bank.test_preds)
    assert noisy_a.fit_oracle is None
    assert noisy_a.meta["label_noise"]["rate"] == pytest.approx(0.15)

    # Check conditional flip rates on each original class.
    for cls in (0, 1):
        mask = bank.fit_y == cls
        rate = float(np.mean(noisy_a.fit_y[mask] != bank.fit_y[mask]))
        assert 0.12 < rate < 0.18

    # Zero noise preserves labels and fit_oracle.
    clean = degrade_fit(bank, fit_n=10000, label_noise=0.0, seed=0)
    assert np.array_equal(clean.fit_y, bank.fit_y)
    assert clean.fit_oracle is not None

    # Reduced fit size and multiclass flips work cleanly.
    small = degrade_fit(bank, fit_n=1024, label_noise=0.15, seed=3)
    assert small.fit_preds.shape[0] == 1024
    assert 0 < int(small.fit_y.sum()) < 1024

    mc = generate_dataset("multiclass_committee", n_per_split=2000, seed=7)
    mc_noisy = degrade_fit(mc, fit_n=2000, label_noise=0.20, seed=7)
    flip_rate = float(np.mean(mc_noisy.fit_y != mc.fit_y))
    assert 0.15 < flip_rate < 0.25
    assert set(np.unique(mc_noisy.fit_y)).issubset(set(range(mc.n_classes)))
    assert np.array_equal(mc_noisy.test_y, mc.test_y)


def test_f2_source_sampling_preserves_count_and_aligns_group_metadata():
    bank = generate_dataset("grouped_rare_event", n_per_split=4096, seed=0)
    sub = degrade_fit(bank, fit_n=1024, label_noise=0.0, seed=5, sampling="source")

    assert sub.fit_preds.shape[0] == 1024
    assert sub.fit_y.shape[0] == 1024
    assert sub.meta["sampling"]["fit_n"] == 1024
    assert sub.meta["sampling"]["requested_fit_n"] == 1024
    assert sub.meta["sampling"]["policy"] == "source"
    assert sum(sub.meta["sampling"]["fit_class_counts"]) == 1024
    assert np.array_equal(sub.test_y, bank.test_y)
    assert np.array_equal(sub.test_preds, bank.test_preds)

    fit_groups = sub.meta["evaluation_groups"]["fit"]
    assert len(fit_groups["scene_id"]) == 1024
    assert len(fit_groups["specialist_region"]) == 1024

    # Verify metadata alignment by value against the original rows.
    orig_groups = bank.meta["evaluation_groups"]["fit"]
    # Recover chosen row indices via exact matching of the first model probabilities.
    orig_p = bank.fit_preds[:, 0, 1]
    sub_p = sub.fit_preds[:, 0, 1]
    for k in (0, 17, 511, 1023):
        matches = np.flatnonzero(np.isclose(orig_p, sub_p[k], rtol=0.0, atol=0.0))
        assert len(matches) >= 1
        assert any(
            orig_groups["scene_id"][idx] == fit_groups["scene_id"][k]
            and orig_groups["specialist_region"][idx] == fit_groups["specialist_region"][k]
            and bank.fit_y[idx] == sub.fit_y[k]
            for idx in matches
        )

    # Full held-out split remains unchanged.
    full = degrade_fit(bank, fit_n=4096, label_noise=0.0, seed=5, sampling="source")
    assert np.array_equal(full.fit_preds, bank.fit_preds)
    assert np.array_equal(full.fit_y, bank.fit_y)
    assert np.array_equal(
        full.meta["evaluation_groups"]["fit"]["scene_id"],
        orig_groups["scene_id"],
    )

    # Explicit legacy_balanced replay path remains available.
    legacy = degrade_fit(bank, fit_n=1024, label_noise=0.0, seed=0, sampling="legacy_balanced")
    assert legacy.meta["sampling"]["policy"] == "legacy_balanced"
    assert legacy.meta["sampling"]["requested_fit_n"] == 1024
    assert legacy.meta["sampling"]["fit_n"] == legacy.fit_preds.shape[0]
    assert legacy.fit_preds.shape[0] <= 1024


def test_f3_sweep_table_preserves_noise_and_report_survives_csv_roundtrip(tmp_path):
    scenario = get_scenario("committee")
    df = reliability_sweep(
        scenario,
        methods=["simple_average", "stacking_lr"],
        fit_ns=(256, 512),
        noises=(0.0, 0.15),
        n_per_split=512,
        seed=0,
    )
    tbl = sweep_table(df, "fit_n")
    assert isinstance(tbl.index, pd.MultiIndex)
    assert "label_noise" in tbl.index.names
    assert set(tbl.index.get_level_values("label_noise")) == {0.0, 0.15}
    assert set(tbl.index.get_level_values("fit_n")) == {256, 512}
    save_sweep(df, "fit_n", tmp_path / "sweep")
    assert (tmp_path / "sweep" / "sweep_raw.csv").exists()
    assert (tmp_path / "sweep" / "sweep_by_fit_n.csv").exists()
    assert (tmp_path / "sweep" / "sweep_by_fit_n.png").exists()

    # CSV round-trip with both successful rows (empty error string) and a real failure.
    ev = evaluate_dataset(
        generate_dataset("deadweight", n_per_split=256, seed=1729, n_bad=0),
        methods=["simple_average", "top_n"],
    )
    fail = ev.iloc[[0]].copy()
    fail["method"] = "broken_method"
    fail["error"] = "RuntimeError: boom"
    fail["test_brier"] = np.nan
    mixed = pd.concat([ev, fail], ignore_index=True)

    csv_path = tmp_path / "results.csv"
    mixed.to_csv(csv_path, index=False)
    reloaded = pd.read_csv(csv_path)

    w_mem = winners(mixed)
    w_csv = winners(reloaded)
    assert len(w_mem) == 1
    assert len(w_csv) == 1
    assert w_csv.iloc[0]["best_method"] == w_mem.iloc[0]["best_method"]
    assert w_csv.iloc[0]["best_method"] != "broken_method"

    reg = regret_matrix(reloaded)
    assert "broken_method" not in reg.columns


def test_f4_oracle_versioning_sparse_support_and_expected_excess_brier():
    ks = np.linspace(0.5, 2.5, 6)
    p = expit(ks * np.array([[-7.0, 0.0, 0.0, 0.0, 0.0, 7.0]]))
    preds = np.stack((1.0 - p, p), axis=-1)

    v1 = get_scenario("miscalibration", oracle_version="v1").bayes_oracle(preds, {"ks": ks})
    v2 = get_scenario("miscalibration", oracle_version="v2").bayes_oracle(preds, {"ks": ks})
    assert v1[0, 1] != pytest.approx(0.5, abs=1e-2)
    assert v2[0, 1] == pytest.approx(0.5, abs=1e-9)

    for tr in (0.0, 0.5, 1.0):
        ks_tr = ks**tr
        p_tr = expit(ks_tr * np.array([[-7.0, 0.0, 0.0, 0.0, 0.0, 7.0]]))
        preds_tr = np.stack((1.0 - p_tr, p_tr), axis=-1)
        out = get_scenario(
            "miscalibration", temperature_range=tr, oracle_version="v2"
        ).bayes_oracle(preds_tr, {"ks": ks_tr})
        assert out[0, 1] == pytest.approx(0.5, abs=1e-9)

    for sid, expected_support in (
        ("deadweight", 4),
        ("needle", 3),
        ("high_dim_multiclass", 8),
        ("noisy_fit_labels", 4),
        ("redundant_pool", 1),
    ):
        bank = generate_dataset(sid, n_per_split=256, seed=0)
        assert bank.meta["oracle_n_models"] == expected_support

    needle_df = evaluate_dataset(
        generate_dataset("needle", n_per_split=256, seed=0),
        methods=["simple_average"],
    )
    oracle_row = needle_df[needle_df["method"] == "oracle"].iloc[0]
    assert int(oracle_row["n_models_used"]) == 3
    assert "test_expected_excess_brier" in needle_df.columns
    assert oracle_row["test_expected_excess_brier"] == pytest.approx(0.0, abs=1e-12)

    q = np.array([[0.2, 0.8], [0.7, 0.3]])
    phat = np.array([[0.5, 0.5], [0.6, 0.4]])
    assert expected_excess_brier(phat, q) == pytest.approx(
        float(np.mean(np.sum((phat - q) ** 2, axis=1))), abs=1e-12
    )


def test_f5_paired_pool_sizes_hold_labels_and_oracle_constant():
    banks = paired_pool_sizes("deadweight", [0, 24], n_per_split=1024, seed=1729)
    b0, b24 = banks[0], banks[24]

    assert np.array_equal(b0.fit_y, b24.fit_y)
    assert np.array_equal(b0.test_y, b24.test_y)
    assert np.array_equal(b0.fit_preds, b24.fit_preds[:, : b0.n_models])
    assert np.array_equal(b0.test_preds, b24.test_preds[:, : b0.n_models])
    assert np.allclose(b0.test_oracle, b24.test_oracle)
    assert b0.meta["interventions"][0]["size"] == 0
    assert b24.meta["interventions"][0]["size"] == 24


def test_f7_okapi_islands_adapter_matches_direct_engine():
    pytest.importorskip("okapi")
    import tempfile
    from pathlib import Path

    from okapi import HeterogeneousIslandOkapi
    from okapi.pareto import maximize
    from okapi.selection import row_brier_loss

    assert "okapi_islands" in FACTORIES
    bank = generate_dataset("committee", n_per_split=128, seed=11, k=4)

    adapter = OkapiIslandsMethod(
        population_size=6,
        population_multiplier=1,
        iterations=2,
        max_evaluations=120,
        n_seeds_per_island=2,
        seed=7,
    )
    adapter.fit(bank.fit_preds, bank.fit_y, task=bank.task, n_classes=bank.n_classes)
    adapter_pred = adapter.predict(bank.test_preds)

    assert adapter.actual_evals_ <= 120
    assert len(adapter.evals_per_island_) > 0
    assert sum(adapter.evals_per_island_) == adapter.actual_evals_
    assert adapter.variant_metadata_["engine_class"] == "HeterogeneousIslandOkapi"
    assert adapter.variant_metadata_["optimizer_seed"] == 7

    def _fitness(pred, gt):
        return 1.0 - 0.5 * float(np.mean(row_brier_loss(pred, gt)))

    with tempfile.TemporaryDirectory() as temp:
        d = Path(temp)
        paths = []
        data = bank.fit_preds[:, :, 1:2]
        for i in range(bank.n_models):
            p = d / f"model_{i:03}.npy"
            np.save(p, data[:, i])
            paths.append(p)
        gt = d / "gt.npy"
        np.save(gt, bank.fit_y)
        engine = HeterogeneousIslandOkapi(
            paths,
            gt,
            population_size=6,
            population_multiplier=1,
            tournament_size=3,
            objective_functions=(_fitness,),
            objectives=(maximize,),
            backend="numpy",
            postprocessing_function=None,
            max_depth=None,
            max_nodes=25,
            migration_interval=10,
            migration_count=1,
            memetic_trials=0,
            complexity_mode="dof",
            n_seeds_per_island=2,
            seed=7,
        )
        engine.train(2, max_evaluations=120)
        best, _ = engine.select_pareto_tree(se_factor=1.0, complexity_mode="dof")
        providers = {
            f"model_{i:03}.npy": bank.test_preds[:, i, 1:2] for i in range(bank.n_models)
        }
        raw = np.clip(np.asarray(best.do_pred_on_another_tensors(current_tensors=providers)).ravel(), 0.0, 1.0)
        direct_pred = np.stack([1.0 - raw, raw], axis=1)

    assert np.allclose(adapter_pred, direct_pred, rtol=1e-12, atol=1e-12)
    assert adapter.actual_evals_ == int(engine.total_evaluations)


def test_round2_reference_oracle_support_matches_generators():
    from fusionbench import load_reference_dataset

    for sid, expected_support in (
        ("deadweight", 4),
        ("needle", 3),
        ("high_dim_multiclass", 8),
        ("noisy_fit_labels", 4),
        ("redundant_pool", 1),
    ):
        ref = load_reference_dataset(sid)
        assert ref.meta["oracle_n_models"] == expected_support
        df = evaluate_dataset(ref, methods=["simple_average"]).set_index("method")
        assert int(df.loc["oracle", "n_models_used"]) == expected_support


def test_round2_committee_k2_boundary_numbers():
    from fusionbench.eval.metrics import brier_score

    bank = generate_dataset("committee", k=2, n_per_split=1024, seed=1729)
    avg = bank.test_preds.mean(axis=1)
    ora = bank.test_oracle
    assert int((avg.argmax(axis=1) != ora.argmax(axis=1)).sum()) == 0
    assert brier_score(bank.test_y, avg, 2) == pytest.approx(0.2768, abs=5e-4)
    assert brier_score(bank.test_y, ora, 2) == pytest.approx(0.2350, abs=5e-4)


def test_round2_okapi_islands_isolated_from_global_state_and_records_metadata(tmp_path):
    pytest.importorskip("okapi")
    from okapi.functions import set_multiclass_postprocessing
    from okapi.globals import _passthrough, postprocessing_function, set_postprocessing_function

    bank = generate_dataset("committee", n_per_split=128, seed=1729, k=4)
    prev_pf = postprocessing_function._postprocessing_function
    orig_rng = np.random.get_state()
    try:
        set_postprocessing_function(_passthrough)
        df_default = evaluate_dataset(
            bank,
            methods=[
                OkapiIslandsMethod(
                    population_size=6,
                    population_multiplier=1,
                    iterations=2,
                    max_evaluations=120,
                    n_seeds_per_island=2,
                    seed=0,
                )
            ],
        )
        np.random.set_state(orig_rng)
        set_multiclass_postprocessing()
        df_mc = evaluate_dataset(
            bank,
            methods=[
                OkapiIslandsMethod(
                    population_size=6,
                    population_multiplier=1,
                    iterations=2,
                    max_evaluations=120,
                    n_seeds_per_island=2,
                    seed=0,
                )
            ],
        )
        # Global multiclass postprocessor must remain restored after fit/predict.
        assert postprocessing_function._postprocessing_function is not _passthrough
    finally:
        set_postprocessing_function(prev_pf)
        np.random.set_state(orig_rng)

    r1 = df_default[df_default["method"] == "okapi_islands"].iloc[0]
    r2 = df_mc[df_mc["method"] == "okapi_islands"].iloc[0]
    assert r1["test_brier"] == pytest.approx(r2["test_brier"], abs=0.0)
    assert r1["best_nodes"] == r2["best_nodes"]
    assert r1["actual_evals"] == r2["actual_evals"]

    # Required provenance metadata survives CSV round-trip.
    csv_path = tmp_path / "islands.csv"
    df_default.to_csv(csv_path, index=False)
    reloaded = pd.read_csv(csv_path)
    row = reloaded[reloaded["method"] == "okapi_islands"].iloc[0]
    for col in (
        "okapi_version",
        "engine_class",
        "objective",
        "selector",
        "optimizer_seed",
        "actual_evals",
        "evals_per_island",
    ):
        assert col in reloaded.columns
    assert row["engine_class"] == "HeterogeneousIslandOkapi"
    assert row["objective"] == "brier_fitness"
    assert row["selector"] == "pareto_1se"
    assert int(row["optimizer_seed"]) == 0
    assert int(row["actual_evals"]) <= 120


def test_round3_runner_protects_metrics_and_degrade_validates_sampling():
    from fusionbench.methods.averaging import SimpleAverage

    bank = generate_dataset("committee", n_per_split=128, seed=11, k=4)
    clean_avg = SimpleAverage()
    spoof_avg = SimpleAverage()
    spoof_avg.variant_metadata_ = {
        "test_brier": 0.0,
        "n_models_used": 95,
        "custom_tag": "kept",
    }
    r_clean = evaluate_dataset(bank, [clean_avg]).set_index("method").loc[clean_avg.name]
    r_spoof = evaluate_dataset(bank, [spoof_avg]).set_index("method").loc[spoof_avg.name]
    assert r_spoof["test_brier"] == pytest.approx(r_clean["test_brier"], abs=0.0)
    assert int(r_spoof["n_models_used"]) == int(r_clean["n_models_used"])
    assert r_spoof["custom_tag"] == "kept"

    with pytest.raises(ValueError, match="Unknown sampling policy"):
        degrade_fit(bank, fit_n=129, sampling="bogus", seed=0)


def test_round3_okapi_raw_fit_rejects_fractional_labels():
    pytest.importorskip("okapi")
    from fusionbench.methods.okapi import OKAPIMethod

    y = np.array([0.0, 0.5, 1.0, 1.0])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    x = np.repeat(np.column_stack([1.0 - p, p])[:, None, :], 3, axis=1)
    for model in (
        OKAPIMethod(n_restarts=1, generations=1, n_seeds=3),
        OkapiIslandsMethod(iterations=1, max_evaluations=30),
    ):
        with pytest.raises(ValueError, match="integer class indices"):
            model.fit(x, y, task="binary", n_classes=2)
