"""Sweeps over base-model competence and validation reliability.

These turn the benchmark from a single table into a *map*: how each method's test
performance varies as (a) base-model accuracy changes, and (b) the validation
(fit) signal is weakened. The reliability sweep is where parameter-light methods
(averaging, fixed operators, parsimonious OKAPI trees) are expected to overtake
flexible meta-learners that overfit a small/noisy fit split.
"""

from __future__ import annotations

import pandas as pd

from fusionbench.eval.degrade import add_optimism, degrade_fit
from fusionbench.eval.runner import evaluate_dataset


def reliability_sweep(scenario, methods, *, fit_ns, noises=(0.0,), n_per_split=50_000,
                      seed=0) -> pd.DataFrame:
    ds = scenario.build(n_per_split=n_per_split, seed=seed)
    frames = []
    for fit_n in fit_ns:
        for noise in noises:
            dd = degrade_fit(ds, fit_n=fit_n, label_noise=noise, seed=seed)
            df = evaluate_dataset(dd, methods)
            df["fit_n"] = fit_n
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
) -> pd.DataFrame:
    """Measure learning curves over fitting sample sizes on a fixed held-out test size.

    Accepts a single Scenario / scenario ID or a sequence of them. For each
    ``(scenario, seed)`` pair, generates one bank of size ``max(max(fit_ns), test_n)``
    so nested ``fit_n`` slices are paired on the exact same held-out test split.
    """
    from fusionbench.scenarios.base import Scenario
    from fusionbench.scenarios.registry import get_scenario

    items = [scenarios] if isinstance(scenarios, (str, Scenario)) else list(scenarios)
    if not items:
        raise ValueError("Provide at least one scenario")
    fit_sizes = [int(n) for n in fit_ns]
    if not fit_sizes or any(n < 2 for n in fit_sizes):
        raise ValueError("fit_ns must contain integers >= 2")
    n_draw = max(max(fit_sizes), int(test_n))
    frames = []
    for item in items:
        sc = get_scenario(item) if isinstance(item, str) else item
        for seed in seeds:
            ds = sc.build(n_per_split=n_draw, seed=int(seed))
            # Restrict test split to test_n while keeping paired fit prefixes.
            if n_draw > test_n:
                from dataclasses import replace

                ds = replace(
                    ds,
                    test_preds=ds.test_preds[:test_n],
                    test_y=ds.test_y[:test_n],
                    test_oracle=(
                        ds.test_oracle[:test_n] if ds.test_oracle is not None else None
                    ),
                )
            for fit_n in fit_sizes:
                dd = degrade_fit(ds, fit_n=fit_n, label_noise=0.0, seed=int(seed))
                df = evaluate_dataset(dd, methods)
                df["fit_n"] = fit_n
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


def sweep_table(df: pd.DataFrame, axis: str) -> pd.DataFrame:
    """Pivot: rows = axis value, cols = method, values = test primary metric."""
    comp = df[(df.method != "oracle") & (df.error.fillna("") == "")].copy()
    primary = comp["primary_metric"].iloc[0]
    comp["test_primary"] = comp[f"test_{primary}"]
    return comp.pivot_table(index=axis, columns="method", values="test_primary")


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
