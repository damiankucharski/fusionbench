"""Compare rankings on fit and test and quantify their observed agreement."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fusionbench.eval.metrics import HIGHER_BETTER
from fusionbench.eval.report import _ok_mask
from fusionbench.provenance import check_paired_data


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2:
        return float("nan")
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def _primary_cols(group: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, bool]:
    primary = group["primary_metric"].iloc[0]
    higher_better = HIGHER_BETTER[primary]
    fit = group[f"fit_{primary}"].to_numpy()
    test = group[f"test_{primary}"].to_numpy()
    return fit, test, higher_better


def reliability_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per-scenario reliability diagnostics on one draw per scenario."""
    if (
        df.duplicated(["scenario", "method"]).any()
        or df.groupby("scenario")["primary_metric"].nunique().gt(1).any()
        or (
            "data_seed" in df
            and df.groupby("scenario")["data_seed"].nunique().gt(1).any()
        )
    ):
        raise ValueError(
            "Select one draw and one primary metric per scenario for reliability diagnostics"
        )
    check_paired_data(df, ["scenario"])
    rows = []
    valid = df[(df["method"] != "oracle") & _ok_mask(df)].sort_values(
        ["scenario", "method"]
    )
    for scenario, group in valid.groupby("scenario", sort=False):
        fit, test, higher_better = _primary_cols(group)
        finite = np.isfinite(fit) & np.isfinite(test)
        if not finite.any():
            continue
        fit, test = fit[finite], test[finite]
        methods = group["method"].to_numpy()[finite]
        pick = np.argmax if higher_better else np.argmin
        fit_best = methods[pick(fit)]
        test_best = methods[pick(test)]
        rows.append(
            {
                "scenario": scenario,
                "primary_metric": group["primary_metric"].iloc[0],
                "n_methods": len(group),
                "selected_by_fit": fit_best,
                "actual_test_best": test_best,
                "selection_correct": bool(fit_best == test_best),
                "spearman_fit_test": _spearman(fit, test),
                "max_abs_gap": float(np.max(np.abs(fit - test))),
            }
        )
    return pd.DataFrame(rows)
