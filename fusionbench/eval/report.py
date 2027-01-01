"""Characterization report for paired fusion experiments."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from fusionbench.eval.metrics import HIGHER_BETTER
from fusionbench.provenance import check_paired_data

# These distinguish experimental conditions. Only data seeds are replicates.
CONDITIONS = (
    "profile",
    "protocol",
    "sampling",
    "bank_n",
    "test_n",
    "label_noise",
    "optimism",
    "accuracy",
    "fit_n",
)


def _ok_mask(df: pd.DataFrame) -> pd.Series:
    """Return True for rows without an error (treating NaN from CSV round-trips as empty)."""
    if "error" not in df.columns:
        return pd.Series(True, index=df.index)
    return df["error"].fillna("").astype(str).eq("")


def add_primary(df: pd.DataFrame) -> pd.DataFrame:
    """Add a ``test_primary`` column using each scenario's primary metric."""
    df = df.copy()
    ok = _ok_mask(df)
    df["test_primary"] = [
        row[f"test_{row['primary_metric']}"] if is_ok else np.nan
        for is_ok, (_, row) in zip(ok, df.iterrows(), strict=True)
    ]
    return df


def _paired_means(df, conditions, scores):
    """Average each score only over complete sets of paired draws.

    Count seeds before removing failures or the oracle. Otherwise a missing
    prediction on a hard draw could improve a method's average.
    """
    keys = [*conditions, "method"]
    draws = [*conditions, "data_seed"] if "data_seed" in df else conditions
    identities = [*draws, "method"]
    if df[identities].isna().any().any() or df.duplicated(identities).any():
        raise ValueError(
            "Expected one row per condition, method and data_seed. "
            "Label repeated draws with distinct seeds and select one configuration."
        )
    check_paired_data(df, draws)
    rows = df.copy()
    rows[scores] = rows[scores].replace([np.inf, -np.inf], np.nan)
    if "data_seed" in rows:
        rows = rows.sort_values("data_seed")
        rows["_draws"] = rows.groupby(conditions)["data_seed"].transform("nunique")
    else:
        rows["_draws"] = 1
    rows.loc[~_ok_mask(rows), scores] = np.nan
    rows = rows[rows["method"] != "oracle"]
    grouped = rows.groupby(keys, observed=True)
    complete = grouped[scores].count().eq(grouped["_draws"].first(), axis=0)
    means = grouped[scores].mean().where(complete)
    if "expected_winner" in rows:
        means["expected_winner"] = grouped["expected_winner"].all()
    return means.reset_index()


def regret_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Condition x method matrix of mean regret on paired seeds (lower is better)."""
    index = ["scenario", *(key for key in CONDITIONS if key in df)]
    if "primary_metric" in df and df["primary_metric"].nunique() > 1:
        index.insert(1, "primary_metric")
    means = _paired_means(df, index, ["regret"])
    matrix = means.pivot(index=index, columns="method", values="regret")
    return matrix.dropna(how="all").dropna(axis=1, how="all")


def _rankings(df: pd.DataFrame):
    """Rank complete methods by mean primary score, breaking exact ties by name."""
    keys = ["scenario", "primary_metric", *(key for key in CONDITIONS if key in df)]
    means = _paired_means(df, keys, ["test_primary", "regret"])
    for values, group in means.dropna(subset=["test_primary"]).groupby(keys):
        condition = dict(zip(keys, values, strict=True))
        higher = HIGHER_BETTER[condition["primary_metric"]]
        yield (
            condition,
            group.sort_values(["test_primary", "method"], ascending=[not higher, True]),
        )


def winners(df: pd.DataFrame) -> pd.DataFrame:
    """Best mean primary score per condition over the same seeds for every contender."""
    rows = []
    for condition, ranking in _rankings(add_primary(df)):
        best = ranking.iloc[0]
        expected = sorted(ranking.loc[ranking["expected_winner"], "method"])
        rows.append(
            {
                **condition,
                "best_test_score": best.test_primary,
                "best_method": best.method,
                "best_regret": best.regret,
                "expected_winners": ", ".join(expected),
                "as_expected": best.method in expected if expected else None,
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "scenario",
            "primary_metric",
            *(key for key in CONDITIONS if key in df),
            "best_test_score",
            "best_method",
            "best_regret",
            "expected_winners",
            "as_expected",
        ],
    )


def save_report(df: pd.DataFrame, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = add_primary(df)
    df.to_csv(out / "results.csv", index=False)

    rmat = regret_matrix(df)
    rmat.to_csv(out / "regret_matrix.csv")
    win = winners(df)
    win.to_csv(out / "winners.csv", index=False)

    lines = ["# fusionbench characterization report", ""]
    if not rmat.empty:
        lines += [
            "## Regret to oracle (lower is better)",
            "",
            rmat.reset_index().round(4).to_markdown(index=False),
            "",
        ]
    lines += [
        (
            "Rankings use mean scores over paired draws within each condition. "
            "Methods with missing or failed draws are excluded."
        ),
        "",
    ]
    for condition, ranking in _rankings(df):
        scenario = condition.pop("scenario")
        metric = condition.pop("primary_metric")
        settings = ", ".join(f"{key}={value}" for key, value in condition.items())
        lines += [
            f"## {scenario}" + (f" ({settings})" if settings else ""),
            "",
            ranking[["method", "test_primary"]]
            .rename(columns={"test_primary": metric})
            .round(4)
            .to_markdown(index=False),
            "",
        ]
    if "error" in df:
        failed = df.loc[~_ok_mask(df), ["scenario", "method", "error"]]
        if not failed.empty:
            lines += ["## Failed methods", "", failed.to_markdown(index=False), ""]
    lines += ["## Per-scenario winners", "", win.round(4).to_markdown(index=False), ""]
    (out / "report.md").write_text("\n".join(lines))
    return out
