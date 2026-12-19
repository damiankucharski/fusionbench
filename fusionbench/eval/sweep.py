"""Sweeps over base-model competence and validation reliability.

These turn the benchmark from a single table into a *map*: how each method's test
performance varies as (a) base-model accuracy changes, and (b) the validation
(fit) signal is weakened. The reliability sweep is where parameter-light methods
(averaging, fixed operators, parsimonious OKAPI trees) are expected to overtake
flexible meta-learners that overfit a small/noisy fit split.
"""

from __future__ import annotations

from numbers import Integral

import pandas as pd

from fusionbench.eval.degrade import add_optimism, degrade_fit
from fusionbench.eval.runner import evaluate_dataset
from fusionbench.eval.sampling import sample_efficiency_bank


def reliability_sweep(
    scenario,
    methods,
    *,
    fit_ns,
    noises=(0.0,),
    n_per_split=50_000,
    seed=0,
    sampling: str = "source",
) -> pd.DataFrame:
    ds = scenario.build(n_per_split=n_per_split, seed=seed)
    frames = []
    for fit_n in fit_ns:
        for noise in noises:
            dd = degrade_fit(
                ds,
                fit_n=fit_n,
                label_noise=noise,
                seed=seed,
                sampling=sampling,
            )
            df = evaluate_dataset(dd, methods)
            df["fit_n"] = len(dd.fit_y)
            df["requested_fit_n"] = fit_n
            df["sampling"] = sampling
            df["label_noise"] = noise
            frames.append(df)
    return pd.concat(frames, ignore_index=True)


def sample_efficiency_sweep(
    scenarios,
    methods,
    *,
    fit_ns=(64, 128, 256, 512, 2048),
    test_n: int = 4096,
    seeds=(0, 1, 2),
    bank_n: int | None = None,
    sampling: str = "source",
) -> pd.DataFrame:
    """Measure learning curves over fitting sample sizes on a fixed held-out test size.

    Accepts a single Scenario / scenario ID or a sequence of them. For each
    ``(scenario, seed)`` pair, draw a single parent bank and keep the held-out
    rows fixed. Source sampling gives exact, nested fit sizes; legacy_balanced
    replays the class-balanced draws used in earlier experiments. Set ``bank_n``
    to a fixed capacity to retain the same data across changes to the size grid.
    """
    from fusionbench.scenarios.base import Scenario
    from fusionbench.scenarios.registry import get_scenario

    items = [scenarios] if isinstance(scenarios, (str, Scenario)) else list(scenarios)
    if not items:
        raise ValueError("Provide at least one scenario")
    fit_sizes = list(fit_ns)
    if not fit_sizes or any(not isinstance(n, Integral) or n < 2 for n in fit_sizes):
        raise ValueError("fit_ns must contain integers >= 2")
    if isinstance(test_n, bool) or not isinstance(test_n, Integral) or test_n < 1:
        raise ValueError("test_n must be a positive integer")
    required = max(max(fit_sizes), test_n)
    if bank_n is None:
        bank_n = required
    elif not isinstance(bank_n, Integral) or bank_n < required:
        raise ValueError("bank_n must be an integer >= max(max(fit_ns), test_n)")
    seeds = tuple(seeds)
    if not seeds:
        raise ValueError("Provide at least one seed")
    if methods is not None and not isinstance(methods, str):
        methods = tuple(methods)
    frames = []
    for item in items:
        sc = get_scenario(item) if isinstance(item, str) else item
        for seed in seeds:
            bank = sc.build(n_per_split=bank_n, seed=seed)
            for fit_n in fit_sizes:
                dd = sample_efficiency_bank(
                    bank, fit_n=fit_n, test_n=test_n, seed=seed, sampling=sampling
                )
                df = evaluate_dataset(dd, methods)
                df["fit_n"] = len(dd.fit_y)
                df["requested_fit_n"] = fit_n
                df["test_n"] = len(dd.test_y)
                df["bank_n"] = bank_n
                df["sampling"] = sampling
                df["data_seed"] = int(seed)
                frames.append(df)
    return pd.concat(frames, ignore_index=True)


def optimism_sweep(scenario, methods, *, deltas, n_per_split=50_000, seed=0) -> pd.DataFrame:
    """Vary validation optimism (verification gap); test split stays clean."""
    ds = scenario.build(n_per_split=n_per_split, seed=seed)
    frames = []
    for delta in deltas:
        dd = add_optimism(ds, delta_max=delta, seed=seed) if delta > 0 else ds
        df = evaluate_dataset(dd, methods)
        df["optimism"] = delta
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def competence_sweep(scenario_cls, methods, *, accuracies, n_per_split=50_000, seed=0,
                     **fixed_knobs) -> pd.DataFrame:
    frames = []
    for acc in accuracies:
        try:
            scenario = scenario_cls(accuracy=acc, **fixed_knobs)
        except TypeError:
            raise SystemExit(
                f"{scenario_cls.__name__} has no 'accuracy' knob; competence sweep "
                "unsupported for this scenario."
            )
        df = evaluate_dataset(scenario.build(n_per_split=n_per_split, seed=seed), methods)
        df["accuracy"] = acc
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def sweep_table(df: pd.DataFrame, axis) -> pd.DataFrame:
    """Pivot: rows = axis value(s), cols = method, values = test primary metric.

    When multiple ``label_noise`` conditions are present and ``axis`` does not
    already include ``"label_noise"``, noise is kept as an index level so distinct
    corruption regimes are never silently averaged together.
    """
    comp = df[(df.method != "oracle") & (df.error.fillna("").astype(str) == "")].copy()
    primary = comp["primary_metric"].iloc[0]
    comp["test_primary"] = comp[f"test_{primary}"]
    if isinstance(axis, str):
        index: str | list[str] = axis
        if (
            axis != "label_noise"
            and "label_noise" in comp.columns
            and comp["label_noise"].nunique(dropna=False) > 1
        ):
            index = ["label_noise", axis]
    else:
        index = list(axis)
    return comp.pivot_table(index=index, columns="method", values="test_primary")


def save_sweep(df: pd.DataFrame, axis: str, out_dir, title: str = "") -> None:
    from pathlib import Path

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "sweep_raw.csv", index=False)
    table = sweep_table(df, axis)
    table.to_csv(out / f"sweep_by_{axis}.csv")
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        if isinstance(table.index, pd.MultiIndex):
            levels = table.index.get_level_values(0).unique().tolist()
            fig, axes = plt.subplots(
                1, len(levels), figsize=(6.2 * len(levels), 4.6), sharey=True
            )
            if len(levels) == 1:
                axes = [axes]
            for ax, level in zip(axes, levels, strict=True):
                sub = table.loc[level]
                sub.plot(marker="o", ax=ax)
                ax.set_xlabel(axis)
                ax.set_ylabel("test primary metric")
                ax.set_title(f"{title or axis} (label_noise={level})")
                if axis == "fit_n":
                    ax.set_xscale("log")
                ax.grid(True, alpha=0.3)
                ax.legend(fontsize=7, ncol=2)
            fig.tight_layout()
            fig.savefig(out / f"sweep_by_{axis}.png", dpi=120)
            plt.close(fig)
        else:
            ax = table.plot(marker="o", figsize=(8, 5))
            ax.set_xlabel(axis)
            ax.set_ylabel("test primary metric")
            ax.set_title(title or f"sweep over {axis}")
            if axis == "fit_n":
                ax.set_xscale("log")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7, ncol=2)
            plt.tight_layout()
            plt.savefig(out / f"sweep_by_{axis}.png", dpi=120)
            plt.close()
    except Exception:
        pass
