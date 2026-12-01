# Threshold Asymmetry

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">threshold_asymmetry</span>
  <span class="fb-badge">Evidence & Calibration</span>
  <span class="fb-badge">6 base models · Binary (2 classes)</span>
  <span class="fb-badge fb-badge--oracle">Exact Bayes oracle</span>
</div>

<p class="fb-lead" markdown="1">Equal skill binary models operating at distinct precision and recall points under class imbalance.</p>

Models practical ensembles whose members were trained with different loss functions or class weights (such as cross entropy alongside focal or Tversky objectives on imbalanced detection tasks). All six base models carry identical underlying discrimination, yet each reports probabilities shifted by a distinct additive logit intercept. Averaging raw probabilities suffers from nonlinear sigmoid distortion across opposite offsets and from a nonzero common shift, while ranking methods such as Top-N discard equally informative shifted models whose standalone Brier loss looks inflated.

## Generative Model & Bayes Oracle

Draw $Y \sim \operatorname{Bernoulli}(\pi)$ with positive prevalence $\pi = \text{positive\_prevalence} = 0.15$ and prior logit $\ell_0 = \log(\pi / (1 - \pi))$. Set signal strength $s = \Phi^{-1}(\text{accuracy})$, where $\Phi^{-1}$ is the standard normal quantile function. For each base model $m \in \{0, \dots, K-1\}$, draw independent noise $\varepsilon_m \sim \mathcal{N}(0, 1)$, form the latent score $t_m = (2Y - 1)s + \varepsilon_m$, and report

$$
\ell_m = \ell_0 + 2 s t_m + b_m, \qquad p_m(1) = \sigma(\ell_m),
$$

where $\sigma(z) = (1 + e^{-z})^{-1}$ is the logistic sigmoid and the model intercepts $b_m$ are evenly spaced across $[-\text{bias\_spread}, +\text{bias\_spread}]$ plus $\text{bias\_shift}$.

| Model columns | Role in the ensemble pool |
| --- | --- |
| `model_0`, `model_1` | Conservative detectors operating with higher precision and lower recall at threshold $0.5$. |
| `model_2` … `model_5` | Progressively more liberal detectors operating with higher recall and lower precision at threshold $0.5$. |

**Bayes-optimal fusion rule**

Recover each model's logit $\ell_m = \log p_m(1) - \log p_m(0)$, subtract its known operating offset $b_m$ and the shared prior $\ell_0$, and sum the resulting independent log likelihood ratios:

$$
\operatorname{logit}\bigl(q^\star(\mathbf{p})\bigr) = \ell_0 + \sum_{m=0}^{K-1} (\ell_m - \ell_0 - b_m).
$$

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/threshold_asymmetry.png" alt="Threshold Asymmetry diagnostic figure">
  <figcaption markdown="1">**Left:** All six base models share identical discrimination yet operate at sharply different precision–recall trade-offs at threshold 0.5 because of their logit intercept offsets. **Middle:** Held-out Brier loss for the best single model selected on the fitting split, simple averaging, Top-N, Caruana selection, logistic stacking, gradient-boosted stacking, and the Bayes oracle. **Right:** Sweeping `bias_spread` shows how each reference baseline tracks or diverges from the Bayes oracle. Evaluated on 1,024 fit / 1,024 test instances (seed 1729).</figcaption>
</figure>

| Method | Models used | Test Brier ↓ | Excess over Oracle |
| --- | ---: | ---: | ---: |
| Best single (model_1) | `1 / 6` | `0.1705` | `+0.1472` |
| Simple average | `6 / 6` | `0.1508` | `+0.1275` |
| Top-N (Brier) | `5 / 6` | `0.1404` | `+0.1171` |
| Caruana (Brier) | `6 / 6` | `0.1376` | `+0.1143` |
| Stacking LR | `6 / 6` | `0.0355` | `+0.0122` |
| Stacking GBDT | `6 / 6` | `0.0510` | `+0.0277` |
| Bayes oracle | `6 / 6` | `0.0233` | — |

## Controlled Interventions

Set `bias_spread=0.0` and `bias_shift=0.0` to verify the calibrated independent control, then widen `bias_spread` or shift `bias_shift` to separate probability averaging and pruning from intercept aware combination in logit space.

```python
from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.methods.averaging import SimpleAverage, TopN
from fusionbench.methods.stacking import StackingLR

baselines = [SimpleAverage(), TopN(metric="brier"), StackingLR(c_value=1.0)]

default_bank = generate_dataset("threshold_asymmetry", n_per_split=1_024, seed=1729)
variant_bank = generate_dataset("threshold_asymmetry", n_per_split=1_024, seed=1729, bias_spread=0.0, bias_shift=0.0)

for label, ds in [("Default", default_bank), ("Zero bias calibrated control", variant_bank)]:
    res = evaluate_dataset(ds, baselines)
    print(f"=== {label} ===")
    print(res[["method", "fit_brier", "test_brier"]].to_string(index=False))
```

| Parameter | Default | Role | Effect |
| --- | --- | --- | --- |
| `bias_spread` | `2.0` | **Primary** | Nonnegative half width of evenly spaced logit intercept offsets across the base models (0.0 removes spread across models). |
| `bias_shift` | `0.75` | **Primary** | Constant additive logit intercept offset shared across every base model in the pool. |
| `positive_prevalence` | `0.15` | **Primary** | Target prevalence of the positive class in [0, 1]. `None` preserves the natural prevalence under fair independent bits. |
| `k` | `6` | Secondary | Number of base models in the pool (positive integer). |
| `accuracy` | `0.8` | Secondary | Target classification accuracy of each base detector on the binary condition it observes. |

??? note "API reference & reproducibility details"
    - **Scenario ID:** `threshold_asymmetry`
    - **Default tensor shape:** `(n_per_split, 6, 2)` · primary metric `brier`
    - **Column identifiers (`model_ids`):** `model_0`, `model_1`, `model_2`, `model_3`, `model_4`, `model_5`
    - **Taxonomy tags:** group `evidence_calibration` · Operational stress.
    - **Packaged offline reference:** `load_reference_dataset("threshold_asymmetry")` (128 fit / 128 test rows, seed `1729`, archive `reference-v7` — see [Reference Provenance](../reference-provenance.md)).
    - **Implementation:** [fusionbench/scenarios/threshold_asymmetry.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/threshold_asymmetry.py)

