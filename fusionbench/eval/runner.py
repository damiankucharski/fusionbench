"""Run methods x scenarios and collect per-(scenario, method) records."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from fusionbench.eval.cost import Timer
from fusionbench.eval.metrics import (
    HIGHER_BETTER,
    METRIC_NAMES,
    expected_excess_brier,
    score,
)
from fusionbench.methods.averaging import CaruanaSelection, TopN
from fusionbench.methods.registry import FACTORIES, default_methods
from fusionbench.provenance import check_paired_data, data_digest
from fusionbench.types import Dataset


def _regret(primary: str, oracle_val: float, method_val: float) -> float:
    """Empirical difference on this test split, positive when the oracle scores better."""
    return (
        (oracle_val - method_val)
        if HIGHER_BETTER[primary]
        else (method_val - oracle_val)
    )


def _readonly(array: np.ndarray) -> np.ndarray:
    """Disallow accidental in-place changes without freezing the caller's array."""
    view = array.view()
    view.flags.writeable = False
    return view


def evaluate_dataset(ds: Dataset, methods=None) -> pd.DataFrame:
    """Fit and score the selected method instances or registry IDs on one bank."""
    if methods is None:
        methods = default_methods()
    elif isinstance(methods, str):
        methods = [methods]
    primary = ds.meta.get("primary_metric", "macro_f1")
    rows = []

    oracle_test = None
    if ds.test_oracle is not None:
        o_test = score(ds.test_y, ds.test_oracle, ds.n_classes)
        o_fit = (
            score(ds.fit_y, ds.fit_oracle, ds.n_classes)
            if ds.fit_oracle is not None
            else dict.fromkeys(METRIC_NAMES, np.nan)
        )
        oracle_test = o_test[primary]
        rows.append(
            _row(
                ds,
                "oracle",
                primary,
                o_fit,
                o_test,
                0.0,
                0.0,
                oracle_test,
                n_models_used=int(ds.meta.get("oracle_n_models", ds.n_models)),
                excess_brier=0.0,
            )
        )

    fit_x = _readonly(ds.fit_preds)
    fit_y = _readonly(ds.fit_y)
    test_x = _readonly(ds.test_preds)
    for method in methods:
        if isinstance(method, str):
            if method not in FACTORIES:
                raise ValueError(f"Unknown fusion method {method!r}")
            method = FACTORIES[method]()
            if not method.available():
                raise ValueError(f"Requested method {method.name!r} is unavailable")
        ft, pt = Timer(), Timer()
        try:
            with ft.measure():
                options = (
                    {"primary_metric": primary}
                    if isinstance(method, (TopN, CaruanaSelection))
                    else {}
                )
                method.fit(
                    fit_x,
                    fit_y,
                    task=ds.task,
                    n_classes=ds.n_classes,
                    **options,
                )
            # A method may reuse its output buffer on the next predict call.
            fit_m = score(fit_y, method.predict(fit_x), ds.n_classes)
            with pt.measure():
                test_pred = method.predict(test_x)
            test_m = score(ds.test_y, test_pred, ds.n_classes)
            excess = (
                expected_excess_brier(test_pred, ds.test_oracle)
                if ds.test_oracle is not None
                else np.nan
            )
        except Exception as exc:  # noqa: BLE001 — record and continue
            rows.append(
                {
                    "scenario": ds.name,
                    "method": method.name,
                    "primary_metric": primary,
                    "n_models_used": np.nan,
                    "n_models_total": ds.n_models,
                    "regret": np.nan,
                    "error": repr(exc),
                }
            )
            continue
        rows.append(
            _row(
                ds,
                method.name,
                primary,
                fit_m,
                test_m,
                ft.elapsed,
                pt.elapsed,
                oracle_test,
                n_models_used=method.n_models_used,
                excess_brier=excess,
            )
        )
        rows[-1]["method_seed"] = getattr(method, "seed", None)
        if isinstance(method, (TopN, CaruanaSelection)):
            rows[-1].update(n_selected=method.n_selected_, fit_metric=method.metric_)
        variant_meta = getattr(method, "variant_metadata_", None)
        if isinstance(variant_meta, dict):
            # Reserve runner-computed metrics, costs, and identifiers.
            for key, value in variant_meta.items():
                rows[-1].setdefault(key, value)

    if not rows:
        raise ValueError(
            "Select a fusion method to evaluate on a dataset without an oracle"
        )
    df = pd.DataFrame(rows)
    df["scenario_id"] = ds.meta.get("scenario_id", ds.name)
    if "scenario_id" in ds.meta and "seed" in ds.meta:
        df["data_seed"] = ds.meta["seed"]
        df["rng_protocol"] = "sequential_fit_test"
    if "scenario_id" in ds.meta and "parameters" in ds.meta:
        settings = ds.meta.get("effective_parameters", ds.meta["parameters"])
        df["scenario_parameters"] = json.dumps(settings, sort_keys=True)
    df["fit_rows"] = len(ds.fit_y)
    df["test_rows"] = len(ds.test_y)
    df["data_sha256"] = data_digest(
        ds.model_ids, ds.fit_preds, ds.fit_y, ds.test_preds, ds.test_y
    )
    df["expected_winner"] = df["method"].isin(ds.expected_winners)
    return df


def _row(
    ds,
    name,
    primary,
    fit_m,
    test_m,
    fit_t,
    pred_t,
    oracle_test,
    *,
    n_models_used=None,
    excess_brier: float = np.nan,
):
    row = {
        "scenario": ds.name,
        "task": ds.task,
        "n_classes": ds.n_classes,
        "primary_metric": primary,
        "method": name,
        "n_models_used": ds.n_models if n_models_used is None else n_models_used,
        "n_models_total": ds.n_models,
        "fit_time_s": fit_t,
        "predict_time_s": pred_t,
        "test_expected_excess_brier": excess_brier,
        "error": "",
    }
    for m in METRIC_NAMES:
        row[f"fit_{m}"] = fit_m[m]
        row[f"test_{m}"] = test_m[m]
    row["val_test_gap"] = fit_m[primary] - test_m[primary]
    if oracle_test is not None and name != "oracle":
        row["regret"] = _regret(primary, oracle_test, test_m[primary])
    else:
        row["regret"] = 0.0 if name == "oracle" else np.nan
    return row


def run_suite(
    scenarios=None, methods=None, n_per_split: int = 50_000, seed: int = 0
) -> pd.DataFrame:
    """Evaluate registered IDs or configured Scenario objects. The default covers standard-v8."""
    from fusionbench.scenarios import get_scenario
    from fusionbench.scenarios.registry import STANDARD_V8_SCENARIOS

    if scenarios is None:
        scenarios = STANDARD_V8_SCENARIOS
    elif isinstance(scenarios, str):
        scenarios = [scenarios]
    if methods is not None and not isinstance(methods, str):
        methods = tuple(methods)
    frames = []
    for sc in scenarios:
        if isinstance(sc, str):
            sc = get_scenario(sc)
        ds = sc.build(n_per_split=n_per_split, seed=seed)
        frame = evaluate_dataset(ds, methods)
        frame["data_seed"] = seed
        frame["rng_protocol"] = "sequential_fit_test"
        frames.append(frame)
    if not frames:
        raise ValueError("Select at least one scenario")
    return pd.concat(frames, ignore_index=True)


def summarize_suite(results, *, weights=None):
    """Average test Brier across draws within scenarios, then over the selected scenarios.

    Return a selected-panel score and a score per represented standard mechanism group.
    Supply the scenario weights from fusionbench.taxonomy to score a particular application.
    A missing or failed method on any selected scenario leaves that panel's score undefined.
    """
    from collections.abc import Mapping

    from fusionbench.taxonomy import MECHANISM_GROUPS, scenario_weights

    rows = results.loc[results["method"] != "oracle"].copy()
    keys = "scenario_id" if "scenario_id" in rows else "scenario"
    if "data_seed" in rows and (
        rows["data_seed"].isna().any()
        or rows.duplicated([keys, "method", "data_seed"]).any()
    ):
        raise ValueError(
            "A benchmark requires one result per scenario, method and data_seed; select one configuration before aggregating"
        )
    if "data_seed" in rows:
        check_paired_data(rows, [keys, "data_seed"])
    if weights is None:
        shares = dict.fromkeys(rows[keys].unique(), 1.0)
    elif isinstance(weights, Mapping):
        shares = scenario_weights(scenarios=weights)
    else:
        raise TypeError("Provide an ID-to-weight mapping or omit weights")
    if not shares or rows.empty:
        raise ValueError("Cannot summarize an empty benchmark")
    # Preserve failed records and distinguish a reported error from a zero loss.
    if "test_brier" not in rows:
        rows["test_brier"] = np.nan
    rows.loc[rows["error"].fillna("").ne(""), "test_brier"] = np.nan
    means = (
        rows.groupby([keys, "method"])["test_brier"]
        .agg(lambda v: v.mean(skipna=False))
        .unstack("method")
    )
    if "data_seed" in rows:
        # Keep the paired seed set common to methods when combining saved run results.
        expected = rows.groupby(keys)["data_seed"].nunique()
        counts = rows.groupby([keys, "method"])["data_seed"].nunique().unstack("method")
        means = means.where(counts.eq(expected, axis=0))
    panels = {"selected": shares}
    for group, names in MECHANISM_GROUPS.items():
        if local := {s: shares[s] for s in names if s in shares}:
            panels[group] = local
    records = []
    for group, local in panels.items():
        subset = means.reindex(local)
        mass = list(local.values())
        for method, scores in subset.items():
            seen = int(np.isfinite(scores).sum())
            records.append(
                {
                    "group": group,
                    "method": method,
                    "scenarios": len(local),
                    "scored": seen,
                    "mean_brier": np.average(scores, weights=mass)
                    if seen == len(local)
                    else np.nan,
                }
            )
    return pd.DataFrame(records)
