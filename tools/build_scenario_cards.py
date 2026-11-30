"""Refresh the dataset cards and their reproducible figures from the repository root."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import matplotlib
import numpy as np
import yaml

from fusionbench import generate_dataset, get_scenario, load_reference_dataset
from fusionbench.scenarios.native_switch import conditional_probability
from fusionbench.scenarios.registry import SCENARIOS, STANDARD_SCENARIOS
from fusionbench.taxonomy import MECHANISM_GROUPS, PURPOSE_TAGS

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
CARDS = ROOT / "docs/site/scenarios"
SEED = 1729
ROWS = 4096


def parameter_defaults(cls):
    defaults = {}
    for parent in reversed(cls.__mro__):
        for name, parameter in inspect.signature(parent.__init__).parameters.items():
            if parameter.default is not inspect.Parameter.empty:
                defaults[name] = parameter.default
    return defaults


def brier_by_provider(preds, labels):
    targets = np.eye(preds.shape[-1])[labels]
    return ((preds - targets[:, None, :]) ** 2).sum(axis=-1).mean(axis=0)


def plot_provider_scores(ax, bank):
    indices = np.arange(bank.n_models)
    fit = brier_by_provider(bank.fit_preds, bank.fit_y)
    test = brier_by_provider(bank.test_preds, bank.test_y)
    mean_score = brier_by_provider(
        bank.test_preds.mean(axis=1, keepdims=True), bank.test_y
    )[0]
    ax.plot(indices, fit, ".", label="Fit providers", color="#2563a0")
    ax.plot(indices, test, "+", label="Test providers", color="#bb521e")
    ax.axhline(mean_score, ls="--", color="#444", label="Test mean fusion")
    if bank.n_models <= 12:
        ax.set_xticks(indices, bank.model_ids, rotation=45, ha="right")
    else:
        ax.set_xlabel("Provider index (bank order)")
    ax.set(ylabel="Brier (class sum)", title="Individual provider and mean-fusion loss")
    ax.legend(fontsize=8)


def plot_confusion(ax, bank):
    predicted = bank.test_preds.mean(axis=1).argmax(axis=-1)
    counts = np.zeros((bank.n_classes, bank.n_classes), dtype=int)
    np.add.at(counts, (bank.test_y, predicted), 1)
    totals = counts.sum(axis=1, keepdims=True)
    matrix = np.divide(
        counts, totals, out=np.zeros_like(counts, dtype=float), where=totals != 0
    )
    image = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues")
    for (row, col), value in np.ndenumerate(matrix):
        if value >= 0.01:
            ax.text(
                col,
                row,
                f"{value:.0%}",
                ha="center",
                va="center",
                color="white" if value > 0.55 else "#17273b",
                fontsize=7,
            )
    classes = range(bank.n_classes)
    ax.set(
        xticks=classes,
        yticks=classes,
        xlabel="Predicted class",
        ylabel="True class",
        title="Mean-fusion confusion on test",
    )
    return image


def plot_detail(fig, ax, bank, scenario_id):
    if bank.task == "multiclass":
        fig.colorbar(
            plot_confusion(ax, bank), ax=ax, label="Fraction within true class"
        )
        return "Right: test confusion matrix for the provider mean, normalized within each true class."
    if scenario_id in {"native_switch", "native_close_switch"}:
        scenario = get_scenario(scenario_id)
        grid = np.linspace(0.001, 0.999, 200)
        a, b = np.meshgrid(grid, grid)
        q = conditional_probability(
            a, b, scenario.mixing, close=scenario_id == "native_close_switch"
        )
        image = ax.imshow(
            q, extent=(0, 1, 0, 1), origin="lower", vmin=0, vmax=1, cmap="viridis"
        )
        ax.set(xlabel="Operand A", ylabel="Operand B", title="Planted switch law")
        fig.colorbar(image, ax=ax, label="Positive label probability")
        return "Right: conditional label law over operand probabilities. This grid illustrates the rule, including scores outside the sampled support."
    if scenario_id == "compositional_switch":
        roles = get_scenario(scenario_id).roles
        a, b, c, d = bank.test_preds[:, roles, 1].T
        first, second = np.minimum(a, b), np.minimum(c, d)
        ax.scatter(
            first,
            second,
            c=bank.test_oracle[:, 1],
            s=10,
            cmap="viridis",
            vmin=0,
            vmax=1,
            alpha=0.7,
        )
        ax.plot((0, 1), (0, 1), "--", color="#666", linewidth=0.8)
        ax.set(
            xlim=(0, 1),
            ylim=(0, 1),
            xlabel="min(A, B)",
            ylabel="min(C, D)",
            title="Activation of the two branches",
        )
        fig.colorbar(ax.collections[0], ax=ax, label="Positive label probability")
        return "Right: each test row mapped to the minima of the two branches. The larger minimum sets the oracle probability."
    if scenario_id == "miscalibration":
        for i in (0, bank.n_models - 1):
            scores = bank.test_preds[:, i, 1]
            bins = np.minimum((10 * scores).astype(int), 9)
            n = np.bincount(bins, minlength=10)
            x = np.bincount(bins, weights=scores, minlength=10)
            y = np.bincount(bins, weights=bank.test_y, minlength=10)
            observed = n > 0
            ax.plot(
                x[observed] / n[observed],
                y[observed] / n[observed],
                "o-",
                label=bank.model_ids[i],
            )
        ax.plot((0, 1), (0, 1), "--", color="#666", linewidth=0.8)
        ax.set(
            xlim=(0, 1),
            ylim=(0, 1),
            xlabel="Mean report in bin",
            ylabel="Observed positive fraction",
            title="Test reliability by logit scale",
        )
        ax.legend(fontsize=8)
        return "Right: reliability of the weakest and strongest logit multipliers in ten equal-width probability bins. Empty bins are omitted."
    groups = bank.meta.get("evaluation_groups", {}).get("test", {})
    if "scene_id" in groups:
        _, scenes = np.unique(groups["scene_id"], return_inverse=True)
        rates = np.bincount(scenes, weights=bank.test_y) / np.bincount(scenes)
        ax.hist(rates, bins=np.linspace(0, 1, 11), color="#2563a0")
        ax.set(
            xlabel="Observed positive fraction",
            ylabel="Test scenes",
            title="Event prevalence by scene",
        )
        return "Right: observed positive fraction in each test scene. Each scene contributes once."
    mean_score = bank.test_preds[:, :, 1].mean(axis=1)
    q = bank.test_oracle[:, 1]
    points = ax.hexbin(
        mean_score,
        q,
        extent=(0, 1, 0, 1),
        gridsize=24,
        mincnt=1,
        bins="log",
        cmap="Blues",
    )
    ax.plot((0, 1), (0, 1), "--", color="#666", linewidth=0.8)
    ax.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="Mean provider probability",
        ylabel="Oracle probability",
        title="Mean fusion versus test oracle",
    )
    fig.colorbar(points, ax=ax, label="Rows (log scale)")
    return "Right: paired mean-fusion and oracle probabilities. The diagonal marks agreement."


def plot_card(scenario_id, bank):
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 3.3), layout="constrained")
    plot_provider_scores(left, bank)
    caption = plot_detail(fig, right, bank, scenario_id)
    fig.savefig(CARDS / "figures" / f"{scenario_id}.png", dpi=150)
    plt.close(fig)
    return caption


def markdown_card(scenario_id, cls, card, definitions):
    bank = generate_dataset(scenario_id, n_per_split=ROWS, seed=SEED)
    standard = scenario_id in STANDARD_SCENARIOS
    group = next(
        (key for key, ids in MECHANISM_GROUPS.items() if scenario_id in ids), None
    )
    tags = [key for key, ids in PURPOSE_TAGS.items() if scenario_id in ids]
    example = (
        f'bank = generate_dataset("{scenario_id}", n_per_split={ROWS:_}, seed={SEED})'
    )
    if standard:
        reference = load_reference_dataset(scenario_id)
        access = (
            f"\nLoad the fixed `{reference.meta['reference_bank']}` bank offline with "
            f'`load_reference_dataset("{scenario_id}")`. It contains {len(reference.fit_y)} fit '
            f"and {len(reference.test_y)} test rows from seed {reference.meta['seed']}. "
            "See [reference provenance](../reference-provenance.md) for checksums and replay details."
        )
    else:
        access = "\nThis generator is available by explicit ID. Packaged reference banks cover the standard panel."
    provider_names = ", ".join(f"`{name}`" for name in bank.model_ids[:8])
    if bank.n_models > 8:
        provider_names += f", …, `{bank.model_ids[-1]}`"
    source = cls.__module__.replace(".", "/") + ".py"
    parameters = parameter_defaults(cls)
    parameter_rows = [
        f"| `{key}` | `{json.dumps(default)}` | "
        f"{'Optional display name recorded on the generated dataset.' if key == 'name' else definitions[key]} |"
        for key, default in parameters.items()
    ]
    parameter_table = "\n".join(parameter_rows)
    decisive = (
        f"\n\nDecisive case in this generator. {card['decisive']}"
        if "decisive" in card
        else ""
    )
    classification = (
        f"Standard panel `standard-v6` · group `{group}` · "
        + ", ".join(f"`{tag}`" for tag in tags)
        if standard
        else "Additional generator"
    )
    caption = plot_card(scenario_id, bank)
    return f"""# {scenario_id}

{card["mechanism"]}

{classification}. Default bank has **{bank.n_models} providers** and **{bank.n_classes} classes**. The suggested headline metric is `{bank.meta["primary_metric"]}`. Provider columns in order are {provider_names}.

## What this tests

{card["use"]}{decisive}

## Oracle

{card["oracle"]}

{("Both `fit_oracle` and `test_oracle` contain probability arrays with one row per example and one column per class." if bank.test_oracle is not None else "Both `fit_oracle` and `test_oracle` are `None`.")}

## Example draw

![Provider Brier scores and a diagnostic view for {scenario_id}](figures/{scenario_id}.png)

Default parameters, {ROWS:,} generated rows per split, seed {SEED}. Left: empirical class-summed Brier loss for each provider on fit and test, plus the test loss of the untrained provider mean. Lower is better. {caption} This is one draw for inspection.

```python
from fusionbench import generate_dataset

{example}
print(bank.meta["effective_parameters"])
```
{access}

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
{parameter_table}

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/{source}) · [Scenario catalog](../scenarios.md)
"""


def main():
    config = yaml.safe_load(
        (ROOT / "tools/scenario_cards.yml").read_text(encoding="utf-8")
    )
    if config["scenarios"].keys() != SCENARIOS.keys():
        raise ValueError(
            "The editorial cards must cover exactly the built-in scenario registry"
        )
    (CARDS / "figures").mkdir(parents=True, exist_ok=True)
    for scenario_id, cls in SCENARIOS.items():
        card = markdown_card(
            scenario_id, cls, config["scenarios"][scenario_id], config["parameters"]
        )
        (CARDS / f"{scenario_id}.md").write_text(card, encoding="utf-8")


if __name__ == "__main__":
    main()
