<div class="fb-hero" markdown="1">

# FusionBench

**Controlled prediction banks for diagnosing classification ensemble fusion.**

Standard ensemble benchmarks conflate model quality, error correlation, nonlinear interaction, overfitting on finite samples, and deployment shift into a single test score. **FusionBench** operates directly in the space of class probabilities predicted by base models, allowing you to isolate individual fusion mechanisms, vary their severity deterministically, and measure how close any combiner comes to the exact Bayes-optimal rule.

</div>

## Why Benchmark Fusion in Prediction Space?

Suppose an ensemble combiner underperforms on a classification task. Was the fusion rule unable to **represent** the optimal interaction? Did the optimiser fail to **find** a valid rule within its budget? Or did **selection variance** on finite data or **distribution shift** destroy a rule that looked strong on validation data?

FusionBench separates these failure modes by treating the collection of probability vectors predicted by the base models, $\mathbf{p}_1, \dots, \mathbf{p}_M$ (each summing to $1$ across the $C$ classes), as the controlled experimental unit:

- **Isolated mechanisms** — 36 standard scenarios spanning 7 disjoint families of ensemble phenomena, plus 2 configurable multiclass confusion generators.
- **Exact Bayes references** — Closed-form conditional posteriors $q^\star(\mathbf{p}_1, \dots, \mathbf{p}_M) = \Pr(Y \mid \mathbf{p}_1, \dots, \mathbf{p}_M)$ wherever tractable, turning raw loss into measurable *excess risk*.
- **Deterministic interventions** — Every generator exposes clean parameters (correlation, fault rate, operating point spread, rare region prevalence, prior shift, shortcut reversal, scene clustering) paired across seeds.
- **Reproducible baselines & sparsity tracking** — Built-in evaluation against simple averaging, Top-N selection, Caruana greedy ensemble selection, logistic and logit stacking, and gradient boosted stacking on identical splits, reporting both predictive loss and inference sparsity (`n_models_used`).

## Quickstart

Install FusionBench (Python 3.11+) from a source checkout:

```bash
python -m pip install .
```

Generate a controlled prediction bank (or load a packaged offline reference) and evaluate fusion baselines on identical splits:

```python
from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.methods.averaging import SimpleAverage, TopN
from fusionbench.methods.stacking import StackingLR

# Eight models with correlated errors + two independent models of equal marginal accuracy
bank = generate_dataset("correlated", n_per_split=1024, seed=1729, corr=0.85)
methods = [SimpleAverage(), TopN(metric="brier"), StackingLR(c_value=1.0)]

scores = evaluate_dataset(bank, methods)
print(scores[["method", "fit_brier", "test_brier"]].to_string(index=False))
```

## Seven Families of Ensemble Mechanisms

<div class="grid cards" markdown>

-   **Evidence & Calibration**

    ---

    Independent calibrated committees, heterogeneous logit temperature distortions, operating point asymmetry under class imbalance, and symmetric multiclass pooling.

    [:octicons-arrow-right-24: Explore 4 scenarios](scenarios.md#evidence-calibration)

-   **Pool Selection**

    ---

    Uninformative noise models, wide pools with few informative members (3 of 100), redundant candidates, selection overfitting, and high dimensional multiclass overfitting.

    [:octicons-arrow-right-24: Explore 5 scenarios](scenarios.md#pool-selection)

-   **Error Dependence**

    ---

    Correlated error blocs, saturated redundant pools, noise suppression via negative weights, polarity-flipping sensors, shared class confusions, and difficulty linked error correlation.

    [:octicons-arrow-right-24: Explore 6 scenarios](scenarios.md#error-dependence)

-   **Structured Rules**

    ---

    Conjunctive vetoes, disjunctive rescues, multi-link chains, non-separable DNF pathways, non-monotone XOR, and cutoff switches.

    [:octicons-arrow-right-24: Explore 9 scenarios](scenarios.md#structured-rules)

-   **Context Routing**

    ---

    Mixture of experts gating, rare regional specialists with noisy cues, neutral fallbacks driven by difficulty, and multiclass pools with dedicated class specialists.

    [:octicons-arrow-right-24: Explore 4 scenarios](scenarios.md#context-routing)

-   **Transfer & Shift**

    ---

    Reversing environment shortcuts, cloned fragile majorities, combined deployment shifts, pure label prevalence shift, and noisy fitting labels.

    [:octicons-arrow-right-24: Explore 5 scenarios](scenarios.md#transfer-shift)

-   **Grouped Sampling**

    ---

    Rare events grouped by scene, where hundreds of rows represent far fewer independent scenes, with correlated scene blocs and specialists.

    [:octicons-arrow-right-24: Explore 3 scenarios](scenarios.md#grouped-sampling)

-   **Diagnostic Methodology**

    ---

    How to decompose excess risk into expressivity, search, and generalisation gaps when developing and auditing fusion algorithms.

    [:octicons-arrow-right-24: Read the methodology](methodology.md)

</div>

## Where to Go Next

| Goal | Guide |
| --- | --- |
| Understand the diagnostic framework behind FusionBench | [Diagnostic Methodology](methodology.md) |
| Browse all 36 standard scenarios and baseline landscape | [Scenario Catalog & Landscape](scenarios.md) |
| Generate seeded splits, save banks, or wrap real base models | [Datasets & Storage](datasets.md) |
| Run paired comparisons, intervention profiles, and transfer grids | [Evaluation Protocol](evaluation.md) |
| Aggregate scores by mechanism family or custom priority profile | [Taxonomy & Scoring](scoring.md) |
| Implement and register a new controlled fusion mechanism | [Adding a Scenario](extend.md) |
