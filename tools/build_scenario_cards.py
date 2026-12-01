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
        return "On the right, pick a row for a true class. Read across to see which classes the average prediction chose for those cases. Entries off the diagonal are mistakes."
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
        return "On the right, choose one score on each axis. The color gives the chance of a positive label under the switch rule. The chart shows the rule over the whole grid, including values between the scores the generator samples."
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
        return "On the right, each dot represents one case. The axes show the lower score in each pair. The color follows whichever pair has the larger value."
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
        return "On the right, follow the two models with the smallest and largest logit multipliers. Near the diagonal, the frequency of positive labels matches the reported probability. Each point averages cases in one of ten probability intervals."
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
        return "On the right, each scene is counted once. The first bar counts scenes with few or no positive cases. Bars farther right identify scenes where the event is more common."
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
    return "On the right, find the average model prediction on the horizontal axis. The vertical axis gives the positive probability from the known generation rule (the oracle). Above the diagonal, the average was too low. Darker cells contain more test cases."


def plot_card(scenario_id, bank):
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 3.3), layout="constrained")
    plot_provider_scores(left, bank)
    caption = plot_detail(fig, right, bank, scenario_id)
    fig.savefig(CARDS / "figures" / f"{scenario_id}.png", dpi=150)
    plt.close(fig)
    return caption


def committee_card(bank):
    reports = bank.test_preds[:, :, 1]
    methods = {
        "One model (m0)": reports[:, 0],
        "Average of ten": reports.mean(axis=1),
        "Oracle using ten": bank.test_oracle[:, 1],
    }
    total = len(bank.test_y)
    correct = [int(((p > 0.5) == bank.test_y).sum()) for p in methods.values()]
    percentages = 100 * np.array(correct) / total

    fig, ax = plt.subplots(figsize=(7, 2.8), layout="constrained")
    bars = ax.barh(list(methods), percentages, color=["#66839a", "#287981", "#264862"])
    ax.bar_label(
        bars,
        labels=[f"{p:.2f}%" for p in percentages],
        label_type="edge",
        padding=-50,
        color="white",
        fontsize=11,
    )
    ax.invert_yaxis()
    ax.set(
        xlim=(0, 100),
        xticks=[0, 25, 50, 75, 100],
        xlabel="Percentage of test cases classified correctly",
    )
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.savefig(CARDS / "figures" / "committee.png", dpi=150)
    plt.close(fig)

    single, average, oracle = correct
    return f"""# When independent models agree

Two models examine the same case. Each puts the chance of a positive result at 75%. Their average is 75%. Should the agreement make you more confident?

In this scenario it should. The generator first flips a fair coin to pick the label. Each model gets its own noisy reading of that label. A model is calibrated: among cases where it reports about 75%, roughly three quarters are positive. Given the label, the readings are independent. If the second model simply copied the first, hearing 75% twice would give you no extra evidence.

## How to combine two readings by hand

A probability of 75% gives **3 to 1 odds** for a positive result on this case: 0.75 divided by 0.25 is 3. Across the whole dataset the generator starts with **1 to 1 odds**. With this balanced starting point and independent readings, you can multiply the odds reported by the models. The **oracle** is the probability obtained using this known rule.

| First model | Second model | Simple average | Combined odds | Oracle probability |
| --- | --- | --- | --- | --- |
| 75% | 50% | 62.5% | 3 × 1 = 3 | 3 / (1 + 3) = **75%** |
| 75% | 75% | 75% | 3 × 3 = 9 | 9 / (1 + 9) = **90%** |
| 75% | 25% | 50% | 3 × ⅓ = 1 | 1 / (1 + 1) = **50%** |

These are illustrative readings. In the first row the second model has no preference. In the second it independently supports the same answer. In the third its evidence exactly cancels the first reading.

For any number of models, let each *pᵢ* be that model’s probability of a positive label on the same case. The simple average is the sum of those probabilities divided by the number of models. To compute the oracle, convert each probability to odds, multiply, and convert back:

**O = ∏ᵢ [pᵢ / (1 − pᵢ)]**

**P(positive given the reports) = O / (1 + O)**

## How often do the methods get the label right?

The default generator simulates ten models, each designed to classify about 75% of cases correctly on its own. For each of the {total:,} held-out cases below, each method predicts positive if its probability exceeds 50%. Accuracy counts how often that decision matches the observed label.

![Test accuracy: one model {percentages[0]:.2f}%, average of ten {percentages[1]:.2f}%, oracle using ten {percentages[2]:.2f}%.](figures/committee.png)

The first model got **{single:,}** labels right. Averaging the ten probabilities got **{average:,}** right. The oracle got **{oracle:,}** right. Most of the accuracy gain on this draw came from combining independent observations. The choice of fusion rule changed the total by only {oracle - average} correct answers. Accuracy also counts 75% and 90% as the same positive decision, which is why the table above compares probabilities separately.

## Reproduce the chart

```python
from fusionbench import generate_dataset

bank = generate_dataset("committee", k=10, accuracy=0.75,
                        n_per_split={ROWS:_}, seed={SEED})
p = bank.test_preds[:, :, 1]  # One row per case, one column per model
for name, probability in [
    ("One model (m0)", p[:, 0]),
    ("Average of all models", p.mean(axis=1)),
    ("Oracle using all models", bank.test_oracle[:, 1]),
]:
    correct = ((probability > 0.5) == bank.test_y).sum()
    print(name, correct, "of", len(bank.test_y))
```

Try changing the number of models to two. At a 50% threshold the simple average and the oracle then agree on the class: both choose positive exactly when the two reports sum to more than one. They can still assign different probabilities, as the worked examples show.

"""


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
    options = ", ".join(
        f"{key}={value!r}" for key, value in card["try_parameters"].items()
    )
    variant = f'variant = generate_dataset("{scenario_id}", n_per_split={ROWS:_}, seed={SEED}, {options})'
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
    descriptions = dict(definitions, name="Optional name for this dataset.")
    if bank.task == "multiclass":
        descriptions["accuracy"] = (
            "Controls how much the true class stands out in the noisy scores. Increasing it typically improves each model’s accuracy."
        )
    parameter_rows = [
        f"| `{key}` | `{json.dumps(default)}` | {descriptions[key]} |"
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
    reference_section = f"""## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
{parameter_table}

## Dataset reference

Scenario ID: `{scenario_id}`. The default configuration has {bank.n_models} models and {bank.n_classes} classes. The benchmark reports `{bank.meta["primary_metric"]}` as its primary metric. The provider columns are {provider_names}.

{classification}.
{access}

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/{source}) · [Scenario catalog](../scenarios.md)
"""
    if scenario_id == "committee":
        return committee_card(bank) + reference_section
    caption = plot_card(scenario_id, bank)
    return f"""# {card["title"]}

{card["intro"]}

{card["example"]}

## Try it

{card["use"]}

```python
from fusionbench import generate_dataset

{example}
{variant}

# First case in the modified dataset. Rows are models and columns are classes.
print(variant.test_preds[0].round(2))
print("Observed class:", variant.test_y[0])
```

## What happens on a sample of 4,096 cases?

![{card["title"]}. Provider scores and the scenario diagnostic.](figures/{scenario_id}.png)

On the left, the dots and crosses show how well each model predicted the labels on the fitting and test examples. Lower scores are better (class-summed Brier loss). The dashed line gives the test score for the simple average of the models.

{caption}

The sample uses the default settings and seed {SEED}.

## How the generator works

{card["mechanism"]}{decisive}

{card["oracle"]}

{("The generator records this reference probability for every class and example in `fit_oracle` and `test_oracle`. Use it to evaluate your fusion rule after fitting." if bank.test_oracle is not None else "The dataset stores `None` in `fit_oracle` and `test_oracle`. Use the held-out labels to score your method.")}

{reference_section}"""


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
