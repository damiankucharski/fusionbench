# Evaluation Protocol

Fit every candidate combiner on the same fitting split and evaluate on the same held-out test split. When `test_oracle` is available, `evaluate_dataset` includes an `oracle` row for reference. Check `scores.error.eq("").all()` before aggregating results.

## Built-In Reference Baselines

FusionBench provides a spectrum of fast, deterministic reference baselines covering unweighted averaging, greedy subset selection, linear stacking, and nonlinear tree boosting:

| Method | Identifier | Sparsity | Behaviour |
| --- | --- | --- | --- |
| **Simple Average** | `simple_average` | Dense ($M$) | Unweighted arithmetic mean $\hat{\mathbf{p}} = \frac{1}{M}\sum_{m=1}^{M} \mathbf{p}_m$ with zero fitted parameters. |
| **Top-N Selection** | `top_n` | Sparse ($\le M$) | Ranks individual base models by fitting loss, evaluates the unweighted average of every prefix $1, \dots, M$, and retains the best prefix for test inference. |
| **Caruana Selection** | `caruana` | Sparse ($\le M$) | Greedy forward ensemble selection with replacement (Caruana et al. 2004), adding up to 25 members to minimise the fitting metric while assigning integer multiplicity weights. |
| **Logistic Stacking** | `stacking_lr` | Dense ($M$) | Regularised multinomial logistic regression ($L_2$, default $C = 1.0$) fitted to flattened, standardised probabilities from the base models. |
| **Logit Stacking** | `stacking_logit` | Dense ($M$) | Logistic regression on transformed log odds. It learns the coefficients from the fitting data, so they can differ from an analytic sum rule. |
| **GBDT Stacking** | `stacking_gbdt` | Dense ($M$) | Shallow histogram gradient boosted trees (`max_depth=3`, `max_iter=100`, `learning_rate=0.05`, `l2_regularization=1.0`) over flattened probabilities, capturing nonlinear gates and cross model dispersion. |

```python
from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.methods.averaging import CaruanaSelection, SimpleAverage, TopN
from fusionbench.methods.stacking import StackingGBDT, StackingLR

bank = generate_dataset("deadweight", seed=11, n_per_split=512, n_bad=12)
baselines = [
    SimpleAverage(),
    TopN(metric="brier"),
    CaruanaSelection(metric="brier"),
    StackingLR(c_value=1.0),
    StackingGBDT(),
]

scores = evaluate_dataset(bank, baselines)
assert scores.error.eq("").all()
cols = ["method", "n_models_used", "fit_brier", "test_brier", "test_average_precision", "test_ece"]
print(scores[cols].to_string(index=False))
```

Passing `TopN(metric="brier")` or `CaruanaSelection(metric="brier")` locks selection to Brier loss summed across classes for all scenarios; omitting `metric` defers to each scenario's declared primary metric.

!!! note "No fourth validation split during fusion fitting"
    In real ensemble pipelines, base models already consume a training split and a validation split; the fusion stage fits on held-out validation predictions before final test evaluation. Creating a fourth split inside each combiner would reduce effective sample size further on scarce or scene grouped data. All built-in baselines therefore operate directly on the single `fit` split using fixed, untuned textbook defaults — never tuned to test outcomes. When comparing or selecting among multiple fusion methods under shift, use `fusionbench transfer-grid`, which explicitly allocates a separate source validation split for method selection.

## Scoring Metrics & Inference Sparsity

The default proper scoring rule across FusionBench is **Brier loss summed across all classes**:

$$
\mathcal{L}_{\text{Brier}}(\hat{\mathbf{p}}, \mathbf{y})
= \frac{1}{N}\sum_{i=1}^{N}\sum_{c=0}^{C-1}\bigl(\hat{p}_{i,c} - \mathbb{1}[y_i = c]\bigr)^2.
$$

For binary classification ($C = 2$), this equals twice the mean squared error of the positive class. When a [test oracle](methodology.md#what-the-oracle-knows) is available, two columns distinguish how the method performed on this draw from how closely its probabilities match the reference:

- **`regret`** compares the method and oracle on the observed test labels using the scenario's primary metric. For Brier loss this is the method's loss minus the oracle's loss. Sampling variation can make it negative.
- **`test_expected_excess_brier`** averages the sum of squared differences between the method's and oracle's probabilities across test examples. It estimates the excess Brier risk without using the realised test labels. It is always nonnegative when defined. The risk interpretation assumes pointwise prediction on new observations. The same oracle evaluated within a [hidden subgroup](methodology.md#what-counts-as-an-observation) can have a different interpretation. A posterior also does not by itself specify the decision threshold that maximizes macro-F1.

Other outputs include:

- **Log-loss** (`fit_log_loss`, `test_log_loss`): multiclass cross entropy, sensitive to overconfident errors.
- **Precision–Recall AUC** (`fit_average_precision`, `test_average_precision`): average precision (macro averaged for multiclass), essential on imbalanced rare event scenarios.
- **Expected Calibration Error** (`fit_ece`, `test_ece`): 15-bin top-label calibration error.
- **Discrete classification metrics**: `accuracy`, `balanced_accuracy`, `macro_precision`, `macro_recall`, `macro_f1`, and `roc_auc`.
- **Inference sparsity** (`n_models_used`, `n_models_total`): the number of base models used by the rule and the full pool size $M$. Selectors such as `top_n` and `caruana` may retain the entire pool.

## Evaluating a Custom Fusion Method

Subclass `fusionbench.methods.base.Method` and implement `fit` and `predict`. The evaluator passes read-only predictions and labels to each method. Make a private copy before any in-place transformation. Return one vector of class probabilities per row, in the dataset's class order. An invalid shape, a negative entry or a row whose sum differs from one by more than `1e-5` produces a method error. Inspect the `error` column before drawing conclusions.

```python
import numpy as np
from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.methods.averaging import SimpleAverage
from fusionbench.methods.base import Method

class GeometricMean(Method):
    name = "geometric_mean"

    def fit(self, fit_preds, fit_y, *, task, n_classes):
        return self

    def predict(self, preds):
        log_p = np.log(np.clip(preds, 1e-6, 1.0)).mean(axis=1)
        exp_p = np.exp(log_p - log_p.max(axis=1, keepdims=True))
        return exp_p / exp_p.sum(axis=1, keepdims=True)

bank = generate_dataset("committee", seed=42, n_per_split=512)
print(evaluate_dataset(bank, [SimpleAverage(), GeometricMean()])[["method", "test_brier"]])
```

## Command-Line Suites, Profiles & Transfer Grids

Run full benchmark suites, mechanism family slices, parameter intervention sweeps, or transfer stress grids directly from the CLI:

=== "Suite & group runs"

    ```bash
    # Quick smoke check across reference baselines
    fusionbench run --suite smoke --methods simple_average top_n stacking_lr \
      --n 128 --seed 7 --out results/smoke

    # Full context routing family
    fusionbench run --suite standard-v8 --group context_routing \
      --methods simple_average top_n caruana stacking_lr stacking_gbdt --n 512 --seed 7 --out results/routing

    # Sample-efficiency curve over fitting sizes (small-N overfitting vs. large-N expressivity)
    fusionbench sweep --kind sample_efficiency --scenario high_dim_multiclass \
      --methods simple_average top_n caruana stacking_lr stacking_gbdt \
      --fit-ns 64 128 256 512 2048 --seeds 0 1 2 --n 4096 --out results/sample-eff
    ```

    Outputs `results.csv` (individual scenario rows), `mechanisms.csv` (group summaries), and `run.json` (exact scenario weights and configuration).

=== "Intervention profiles"

    ```bash
    # Compare independent noise vs. strong error correlation across paired seeds
    fusionbench profiles --scenario correlated \
      --profile independent_noise strong_dependence \
      --seeds 11 12 13 14 15 --fit-rows 256 --test-rows 1024 --out results/corr-profile
    ```

    Inspect available named profiles for any scenario with `fusionbench.profiles.list_profiles(scenario_id)`. Paired differences in `paired.csv` match every method on identical draws.

=== "Transfer stress grid"

    ```bash
    # Evaluate selection across methods under label noise, model swaps, and logit jitter
    fusionbench transfer-grid --preset smoke --out results/transfer-smoke
    ```

    The transfer grid separates fitting data, an independent validation split for selecting among fusion methods, and a perturbed deployment test split.

## Comparing results across runs

A seed identifies a draw **within a sampling protocol**. The two protocols below can share a fit set and still produce different test sets. The default selection metric can also change the fitted ensemble.

| Entry point | How the two splits are generated | Top-N and Caruana selection |
| --- | --- | --- |
| `run_suite` or `fusionbench run` | One generator draws fit, then test | Scenario primary metric, unless the Python method specifies a metric |
| `run_profiles` or `fusionbench profiles` | Independent streams `[seed, 0]` and `[seed, 1]` | Brier loss |

For example, the `reference` profile of `committee` uses its default generator parameters. It still selects the prefix by Brier loss, whereas the suite defaults to macro-F1. Compare methods within a single run when possible. To check a paired comparison across files, match `data_sha256` for the ordered providers, predictions and labels, and check the fitting and scoring rules separately. The digest excludes the oracle. The `run.json` and profile `manifest.json` files also record the code digest and software versions.

In profile results, `data_seed` identifies the sampling seed. The `search_seed` column records the seed passed to each stochastic method. A blank cell denotes a method without that setting. The manifest contains the requested search seed. Changing this seed alone leaves the data fixed. Two searches can still return the same answer.

For a series of draws, `winners()` ranks methods by the mean test score on the same data seeds within each condition. Methods with incomplete scores are excluded from that ranking. Exact ties are broken by method ID. `sweep_table()` keeps distinct scenarios and primary metrics on separate rows. A missing or failed draw leaves the corresponding mean undefined. `reliability_summary()` describes a single draw per scenario. Select a seed and a condition before calling it on repeated experiments.

Use `--kind competence` only for scenarios with an `accuracy` parameter, such as `committee`. Other scenarios can use different controls. For example, `native_switch` exposes `mixing`. A parameter must be valid for every selected scenario.

## How a sample-efficiency curve is drawn

Each point answers the same question. How well does the method predict on a fixed test
set after seeing a given number of fit examples? For each scenario and data seed, the
sweep generates a single parent bank. A run with 64 and 256 fit rows uses the first 64
and the first 256 rows of **one sampled fit order**. The first 64 examples are
identical, down to their order, and both points use exactly the same test examples.

The sampler selects examples from the parent bank as follows.

| Scenario | What a fit size of 64 means |
| --- | --- |
| Ordinary row draws, including `prior_shift` | 64 rows drawn without replacement. Rare classes occur at their source frequency *in expectation*. A small fit sample can miss a class entirely. |
| Scene-based datasets such as `rare_scene_specialist` | With the default scene size of eight, eight complete scenes. Scenes are shuffled as units. A size of 67 includes three rows of a ninth scene. |
| `stratified_pool` | 16 rows from each combination of label and report amplitude. For sizes indivisible by four, the four counts differ by at most one. |

A prefix samples an existing population. For example, `selective_fallback` sets
exact counts of hard cases and fallbacks when it builds the parent. Random fit
prefixes can contain more or fewer hard cases than a newly generated bank of
that smaller size. Its oracle still describes draws from the parent population.

For a custom evaluation, draw a parent bank once and select fit sizes from it:

```python
from fusionbench import generate_dataset
from fusionbench.eval.sampling import sample_efficiency_bank

bank = generate_dataset("rare_scene_specialist", n_per_split=2048, seed=7)
small = sample_efficiency_bank(bank, fit_n=67, test_n=1024, seed=7)
print(small.meta["sampling"]["fit_n_complete_scenes"])  # 8
print(small.meta["sampling"]["fit_n_partial_scenes"])   # 1
```

The Python sweep accepts `bank_n`, also available as `--bank-n` on the CLI.
Choose it once when comparing experiments across multiple size grids. By default
the largest requested fit or test size sets the parent capacity. Increasing it
regenerates both original splits. With source sampling, the rows, labels,
oracles and evaluation-group IDs travel together whenever either split is sampled.

## Optional OKAPI Integration

From a FusionBench checkout, install the optional `okapi` group to use the
tested revision of **OKAPI 2.1**. Both adapters run on NumPy. To check the
installation, run one small comparison and look for four scored methods in
`results/committee/mechanisms.csv` under the `selected` group.

```bash
uv sync --locked --group okapi
uv run --no-sync fusionbench run --scenarios committee --n 128 --methods okapi_islands --out results/committee
```

With pip 25.1 or later, use `python -m pip install . --group okapi` from the
same checkout. The dependency group pins the Git revision in `pyproject.toml`.

The CLI checks for the island evaluation counters before starting. If an
installed method fails during a run, the CLI saves the partial report and
exits with a nonzero status. Check the `error` column in `results.csv`
for the affected scenarios and methods.

Two adapters are registered for comparing single-population and island searches.

- `--methods okapi`: classic single population `Okapi` baseline (`max_fit` selector).
- `--methods okapi_islands`: OKAPI 2.1 `HeterogeneousIslandOkapi` preset with Brier training, DOF Pareto archive, and paired 1-SE selection.

Requesting either `--methods okapi` or `--methods okapi_islands` in `fusionbench run` automatically includes `simple_average`, `top_n`, and `stacking_lr` on the same draws. Evaluation tables automatically record `okapi_version`, `engine_class`, `objective`, `selector`, `optimizer_seed`, `actual_evals`, and (for islands) `evals_per_island` alongside the dataset seeds.
