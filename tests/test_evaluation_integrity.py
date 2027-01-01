"""Fair comparisons require isolated inputs and the same draw for every method."""

import json

import numpy as np
import pandas as pd
import pytest

from fusionbench import (
    evaluate_dataset,
    generate_dataset,
    get_scenario,
    run_suite,
    summarize_suite,
)
from fusionbench.cli import main
from fusionbench.methods.base import Method
from fusionbench.methods.registry import FACTORIES, seed_method
from fusionbench.profiles import run_profiles, summarize_profiles


@pytest.mark.parametrize("target", ["labels", "fit", "test"])
def test_failed_writes_do_not_affect_later_methods_or_callers(target):
    class InPlace(Method):
        name = "in_place"

        def fit(self, x, y, **kwargs):
            if target == "labels":
                y[:] = 0
            if target == "fit":
                x[:] = 0.5
            self.training = x

        def predict(self, x):
            if target == "test" and not np.shares_memory(x, self.training):
                x[:] = 0.5
            return x.mean(axis=1)

    ds = generate_dataset("committee", n_per_split=128, seed=0)
    arrays = ds.fit_preds, ds.fit_y, ds.test_preds
    originals = [a.copy() for a in arrays]
    rows = evaluate_dataset(ds, ["simple_average", InPlace(), "simple_average"])
    assert "read-only" in rows.loc[rows.method == "in_place", "error"].item()
    averages = rows.loc[rows.method == "simple_average"]
    assert averages.error.eq("").all()
    assert averages.test_brier.nunique() == averages.fit_brier.nunique() == 1
    for original, current in zip(originals, arrays, strict=True):
        assert current.flags.writeable
        np.testing.assert_array_equal(original, current)


@pytest.mark.parametrize(
    "row", [[0, 0], [1, 1], [-0.1, 1.1], [1, np.nan], [1], [0, 0, 1]]
)
def test_invalid_probabilities_are_recorded_as_method_errors(row):
    class Invalid(Method):
        def predict(self, x):
            return np.tile(row, (len(x), 1))

    ds = generate_dataset("committee", n_per_split=32, seed=0)
    rows = evaluate_dataset(ds, [Invalid(), "simple_average"]).set_index("method")
    assert "predictions" in rows.loc["method", "error"]
    assert np.isnan(rows.loc["method", "test_brier"])
    assert np.isnan(rows.loc["method", "test_expected_excess_brier"])
    assert rows.loc["simple_average", "error"] == ""


@pytest.mark.parametrize(
    "method", ["okapi", "okapi_islands", "stacking_gbdt", "tpot", "nsga3"]
)
def test_registry_seeds_every_stochastic_adapter(method):
    instance = FACTORIES[method]()
    assert seed_method(instance, 73) == instance.seed == 73


def test_profiles_record_real_estimator_seeds_and_selection(monkeypatch, tmp_path):
    model = FACTORIES["stacking_gbdt"](max_iter=2)
    monkeypatch.setitem(FACTORIES, "stacking_gbdt", lambda: model)
    result = run_profiles(
        scenarios=["committee"],
        profiles=["reference"],
        seeds=[1729],
        search_seed=73,
        methods=["top_n", "stacking_gbdt"],
        fit_rows=128,
        test_rows=128,
        out=tmp_path,
    )["cells"]
    rows = result.set_index("method")
    assert rows.loc["stacking_gbdt", "search_seed"] == model.model.random_state == 73
    assert pd.isna(rows.loc["top_n", "search_seed"])
    assert rows.loc["top_n", "fit_metric"] == "brier"
    assert result.data_sha256.nunique() == 1
    assert json.loads(rows.loc["stacking_gbdt", "method_parameters"])["seed"] == 73
    suite = run_suite("committee", ["top_n"], n_per_split=128, seed=1729)
    assert suite.loc[suite.method == "top_n", "fit_metric"].item() == "macro_f1"
    assert set(suite.rng_protocol).isdisjoint(result.rng_protocol)
    assert set(suite.data_sha256).isdisjoint(result.data_sha256)
    result.loc[result.method == "top_n", "data_sha256"] = suite.data_sha256.iloc[0]
    with pytest.raises(ValueError, match="identical input"):
        summarize_profiles(result)


def test_island_profile_passes_seed_to_optimizer(monkeypatch):
    pytest.importorskip("okapi")
    model = FACTORIES["okapi_islands"](iterations=1, max_evaluations=60)
    monkeypatch.setitem(FACTORIES, "okapi_islands", lambda: model)
    rows = run_profiles(
        scenarios=["committee"],
        profiles=["reference"],
        fit_rows=32,
        test_rows=32,
        search_seed=73,
        methods=["okapi_islands"],
    )["cells"]
    recorded = rows.loc[rows.method == "okapi_islands", "search_seed"].item()
    assert recorded == model.variant_metadata_["optimizer_seed"] == 73


def test_same_scenario_id_and_seed_do_not_imply_paired_observations():
    def run(k, method):
        return run_suite(
            [get_scenario("committee", k=k)], [method], n_per_split=64, seed=13
        )

    a, b = run(2, "top_n"), run(2, "simple_average")
    assert set(a.data_sha256) == set(b.data_sha256)
    summarize_suite(pd.concat([a, b]))
    with pytest.raises(ValueError, match="identical input"):
        summarize_suite(pd.concat([a, run(3, "simple_average")]))


def test_cli_records_resolved_bank_and_software(tmp_path):
    main(
        [
            "run",
            "--scenarios",
            "committee",
            "--n",
            "32",
            "--param",
            "k=2",
            "--methods",
            "stacking_lr",
            "--out",
            str(tmp_path),
        ]
    )
    config = json.loads((tmp_path / "run.json").read_text())
    (bank,) = config["banks"]
    assert bank["effective_parameters"]["accuracy"] == 0.75
    assert bank["effective_parameters"]["k"] == 2
    assert config["method_parameters"]["stacking_lr"]["c_value"] == 1
    assert len(config["software"]["fusionbench_python_sha256"]) == 64
    raw = pd.read_csv(tmp_path / "results.csv")
    assert set(raw.data_sha256) == {bank["data_sha256"]}
    assert set(raw.rng_protocol) == {config["rng_protocol"]}


def test_cli_requires_explicit_replacement(tmp_path):
    args = ["generate", "--scenarios", "committee", "--n", "16", "--out", str(tmp_path)]
    main(args)
    with pytest.raises(SystemExit, match="overwrite"):
        main(args + ["--seed", "1"])
    main(args + ["--seed", "1", "--overwrite"])


@pytest.mark.parametrize(
    "extra",
    [
        ["--kind", "competence", "--accuracies", "0.6", "0.95"],
        ["--kind", "reliability", "--accuracies", "0.6"],
        ["--kind", "optimism", "--seeds", "1", "2"],
    ],
)
def test_cli_rejects_ignored_settings_before_writing(extra, tmp_path):
    with pytest.raises(SystemExit, match="accuracy|accuracies|seeds"):
        main(
            [
                "sweep",
                "--scenario",
                "native_switch",
                "--n",
                "32",
                "--out",
                str(tmp_path),
                *extra,
            ]
        )
    assert not list(tmp_path.iterdir())


def test_saved_draw_keeps_seed_and_generator_config(tmp_path):
    from fusionbench import load_dataset, save_dataset

    original = generate_dataset("committee", k=2, seed=13, n_per_split=32)
    restored = load_dataset(save_dataset(original, tmp_path))
    result = evaluate_dataset(restored, ["simple_average"])
    assert set(result.data_seed) == {13}
    assert set(result.rng_protocol) == {"sequential_fit_test"}
    assert json.loads(result.scenario_parameters.iloc[0])["k"] == 2


def test_repeats_must_share_generator_settings_even_with_one_display_name():
    from fusionbench.eval.report import winners

    data = pd.concat(
        [
            run_suite(
                [get_scenario("grouped_rare_event", common_error_share=share)],
                ["simple_average"],
                seed=seed,
                n_per_split=32,
            )
            for seed, share in [(0, 0), (1, 0.75)]
        ],
        ignore_index=True,
    )
    assert data.scenario.nunique() == 1
    for aggregate in (summarize_suite, winners):
        with pytest.raises(ValueError, match="one generator configuration"):
            aggregate(data)


def test_nonfinite_metric_cannot_win_reliability_diagnostics():
    from fusionbench.eval.reliability import reliability_summary

    rows = run_suite("committee", ["simple_average", "top_n"], n_per_split=32)
    rows.loc[rows.method == "top_n", ["fit_macro_f1", "test_macro_f1"]] = np.nan
    summary = reliability_summary(rows)
    assert (
        summary.selected_by_fit.item()
        == summary.actual_test_best.item()
        == "simple_average"
    )
    assert np.isnan(summary.spearman_fit_test.item())
