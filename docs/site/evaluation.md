# Evaluation Protocol

A valid fusion comparison fits every candidate combiner on the **exact same fitting split** and scores all resulting ensemble predictions on the **exact same held-out test split**. When a scenario supplies a Bayes posterior, `evaluate_dataset` automatically appends an `oracle` row for reference. Any exception raised by a method is captured in the `error` column rather than aborting a suite run; always verify `scores.error.eq("").all()` before aggregating.

## Built-In Reference Baselines

FusionBench provides a spectrum of fast, deterministic reference baselines covering unweighted averaging, greedy subset selection, linear stacking, and nonlinear tree boosting:

| Method | Identifier | Sparsity | Behaviour |
| --- | --- | --- | --- |
| **Simple Average** | `simple_average` | Dense ($M$) | Unweighted arithmetic mean $\hat{\mathbf{p}} = \frac{1}{M}\sum_{m=1}^{M} \mathbf{p}_m$ with zero fitted parameters. |
| **Top-N Selection** | `top_n` | Sparse ($\le M$) | Ranks individual base models by fitting loss, evaluates the unweighted average of every prefix $1, \dots, M$, and retains the best prefix for test inference. |
| **Caruana Selection** | `caruana` | Sparse ($\le M$) | Greedy forward ensemble selection with replacement (Caruana et al. 2004), adding up to 25 members to minimise the fitting metric while assigning integer multiplicity weights. |
| **Logistic Stacking** | `stacking_lr` | Dense ($M$) | Regularised multinomial logistic regression ($L_2$, default $C = 1.0$) fitted to flattened, standardised probabilities from the base models. |
| **Logit Stacking** | `stacking_logit` | Dense ($M$) | Regularised multinomial logistic regression fitted to logit transformed probabilities, matching exact independent log odds summation. |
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

For binary classification ($C = 2$), this convention equals twice the squared error of the positive class, keeping binary and multiclass losses directly comparable. Alongside Brier loss, `evaluate_dataset` automatically computes:

- **Log-loss** (`fit_log_loss`, `test_log_loss`): multiclass cross entropy, sensitive to overconfident errors.
- **Precision–Recall AUC** (`fit_average_precision`, `test_average_precision`): average precision (macro averaged for multiclass), essential on imbalanced rare event scenarios.
- **Expected Calibration Error** (`fit_ece`, `test_ece`): 15-bin top-label calibration error.
- **Discrete classification metrics**: `accuracy`, `balanced_accuracy`, `macro_precision`, `macro_recall`, `macro_f1`, and `roc_auc`.
- **Inference sparsity** (`n_models_used`, `n_models_total`): the exact number of base models required at inference time versus the full pool size $M$. Sparse selectors (`best_single`, `top_n`, `caruana`, and compact evolutionary trees such as `okapi`) report strictly fewer queried models than dense stackers, making accuracy versus inference cost trade-offs directly measurable.

## Evaluating a Custom Fusion Method

Subclass `fusionbench.methods.base.Method` and implement `fit` and `predict`:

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

## How a sample-efficiency curve is drawn

Each point answers the same question. How well does the method predict on a fixed test
set after seeing a given number of fit examples? For each scenario and data seed, the
sweep generates a single parent bank. A run with 64 and 256 fit rows uses the first 64
and the first 256 rows of **one sampled fit order**. The first 64 examples are
identical, down to their order, and both points use exactly the same test examples.

The default `sampling="source"` selects examples from the parent bank as follows.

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

For historical curves, use `--sampling legacy_balanced` and the original parent size
and seed. This reproduces the old fit rows and test order. The old policy allocated
an equal quota to each observed class at each fit size. At a requested size of 64
with nine available classes, it could fit on 63 rows, and its fit rows across sizes
need not be nested. Read `requested_fit_n` and `fit_n` in `sweep_raw.csv` for the
requested and actual counts under either policy. Historical replay retains the
original behavior of omitting the fit oracle after class-balanced selection.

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

Two adapters are registered so historical and 2.1 island runs remain distinguishable:

- `--methods okapi`: classic single population `Okapi` baseline (`max_fit` selector).
- `--methods okapi_islands`: OKAPI 2.1 `HeterogeneousIslandOkapi` preset with Brier training, DOF Pareto archive, and paired 1-SE selection.

Requesting either `--methods okapi` or `--methods okapi_islands` in `fusionbench run` automatically includes `simple_average`, `top_n`, and `stacking_lr` on the same draws. Evaluation tables automatically record `okapi_version`, `engine_class`, `objective`, `selector`, `optimizer_seed`, `actual_evals`, and (for islands) `evals_per_island` alongside the dataset seeds.
