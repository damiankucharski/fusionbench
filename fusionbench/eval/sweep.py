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
from fusionbench.eval.report import CONDITIONS, _paired_means, add_primary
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
            )
            df = evaluate_dataset(dd, methods)
            df["fit_n"] = len(dd.fit_y)
            df["requested_fit_n"] = fit_n
            df["sampling"] = "source"
            df["data_seed"] = int(seed)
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
) -> pd.DataFrame:
    """Measure learning curves over fitting sample sizes on a fixed held-out test size.

    Accepts a single Scenario / scenario ID or a sequence of them. For each
    ``(scenario, seed)`` pair, draw a single parent bank and keep the held-out
    rows fixed. Each fit size uses a prefix of one sampled order. Set ``bank_n``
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
                dd = sample_efficiency_bank(bank, fit_n=fit_n, test_n=test_n, seed=seed)
                df = evaluate_dataset(dd, methods)
                df["fit_n"] = len(dd.fit_y)
                df["requested_fit_n"] = fit_n
                df["test_n"] = len(dd.test_y)
                df["bank_n"] = bank_n
                df["sampling"] = "source"
                df["data_seed"] = int(seed)
                frames.append(df)
    return pd.concat(frames, ignore_index=True)


def optimism_sweep(
    scenario, methods, *, deltas, n_per_split=50_000, seed=0
) -> pd.DataFrame:
    """Vary validation optimism (verification gap); test split stays clean."""
    from fusionbench.scenarios._validation import closed_unit

    deltas = [closed_unit(delta, "delta") for delta in deltas]
    if not deltas:
        raise ValueError("Provide at least one optimism delta")
    ds = scenario.build(n_per_split=n_per_split, seed=seed)
    frames = []
    for delta in deltas:
        dd = add_optimism(ds, delta_max=delta, seed=seed) if delta > 0 else ds
        df = evaluate_dataset(dd, methods)
        df["optimism"] = delta
        df["data_seed"] = int(seed)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def competence_sweep(
    scenario_cls, methods, *, accuracies, n_per_split=50_000, seed=0, **fixed_knobs
) -> pd.DataFrame:
    """Vary a scenario's accuracy control on paired draws.

    Accepts a registered ID or a Scenario subclass. Check the full grid before
    fitting so an unsupported control cannot silently produce a flat curve.
    """
    from fusionbench.scenarios.registry import _configured_scenario

    if "accuracy" in fixed_knobs:
        raise ValueError("Set the accuracy grid with accuracies")
    grid = [
        (acc, _configured_scenario(scenario_cls, {**fixed_knobs, "accuracy": acc}))
        for acc in accuracies
    ]
    if not grid:
        raise ValueError("Provide at least one accuracy")
    frames = []
    for acc, scenario in grid:
        df = evaluate_dataset(
            scenario.build(n_per_split=n_per_split, seed=seed), methods
        )
        df["accuracy"] = acc
        df["data_seed"] = int(seed)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def sweep_table(df: pd.DataFrame, axis) -> pd.DataFrame:
    """Mean primary scores over paired draws, retaining distinct conditions.

    Mixed scenarios carry both scenario and primary metric in the index.
    A method missing any draw in a cell receives NaN for that cell.
    """
    axes = [axis] if isinstance(axis, str) else list(axis)
    # A competence sweep changes the generated bank name with each accuracy.
    scenario = "scenario_id" if "accuracy" in df and "scenario_id" in df else "scenario"
    facets = []
    if (
        df[scenario].nunique(dropna=False) > 1
        or df["primary_metric"].nunique(dropna=False) > 1
    ):
        facets.extend([scenario, "primary_metric"])
    facets.extend(
        key for key in CONDITIONS if key in df and df[key].nunique(dropna=False) > 1
    )
    index = [key for key in facets if key not in axes] + axes
    means = _paired_means(add_primary(df), index, ["test_primary"])
    if means.empty:
        raise ValueError("A sweep table requires at least one competing method")
    return means.pivot(index=index, columns="method", values="test_primary")


def save_sweep(df: pd.DataFrame, axis: str, out_dir, title: str = "") -> None:
    from pathlib import Path

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "sweep_raw.csv", index=False)
    table = sweep_table(df, axis)
    table.to_csv(out / f"sweep_by_{axis}.csv")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # The last index level is the horizontal axis. Each remaining combination
    # gets a separate panel and scale, even when the metrics differ.
    facets = table.index.names[:-1]
    panels = table.index.droplevel(-1).unique().tolist() if facets else [()]
    cols = min(3, len(panels))
    rows = (len(panels) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(7 * cols, 4.6 * rows), squeeze=False)
    for ax, key in zip(axes.flat, panels, strict=False):
        sub = table.loc[key] if facets else table
        values = key if isinstance(key, tuple) else (key,)
        settings = dict(zip(facets, values, strict=True))
        metric = (
            settings.pop("primary_metric", None) or df["primary_metric"].unique().item()
        )
        subtitle = ", ".join(f"{k}={v}" for k, v in settings.items())
        ax.set_title("\n".join(filter(None, (title or axis, subtitle))), wrap=True)
        if sub.isna().all().all():
            ax.set_axis_off()
            ax.text(0.5, 0.5, "No complete paired scores", ha="center")
            continue
        sub.plot(marker="o", ax=ax)
        ax.set_xlabel(axis)
        ax.set_ylabel(f"test {metric}")
        if axis == "fit_n":
            ax.set_xscale("log")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, ncol=2)
    for ax in axes.flat[len(panels) :]:
        ax.remove()
    fig.tight_layout()
    fig.savefig(out / f"sweep_by_{axis}.png", dpi=120)
    plt.close(fig)
