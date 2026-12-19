# Logit Miscalibration

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">miscalibration</span>
  <span class="fb-badge">Evidence & Calibration</span>
  <span class="fb-badge">6 base models · Binary (2 classes)</span>
  <span class="fb-badge fb-badge--oracle">Exact Bayes oracle</span>
</div>

<p class="fb-lead" markdown="1">Models of equal accuracy with heterogeneous temperature distortions on the log-odds scale.</p>

Tests whether a fusion method can compensate for heterogeneous confidence calibration. All base models carry identical discriminative information and preserve their binary argmax decisions, but their logits are stretched or compressed by distinct temperature multipliers ranging from 0.5 to 2.5. Uncalibrated probability averaging and unweighted voting are dominated by the overconfident members, inflating both log-loss and Brier score.

## Generative Model & Bayes Oracle

Draw $Y \sim \operatorname{Bernoulli}(0.5)$ and generate $K$ conditionally independent calibrated scores $u_m = \sigma(2 s\, t_m)$ with separation $s = \Phi^{-1}(\text{accuracy})$ (as in `committee`). Assign evenly spaced reference multipliers $\tilde{\kappa}_m \in [0.5, 2.5]$ scaled by the exponent $\gamma = \text{temperature_range}$:

$$
\kappa_m = \tilde{\kappa}_m^{\,\gamma}, \qquad p_m = \sigma\!\left(\kappa_m \operatorname{logit}(u_m)\right).
$$

Values $\kappa_m < 1$ compress probabilities toward $0.5$ (underconfident), whereas $\kappa_m > 1$ push probabilities toward $0$ and $1$ (overconfident) without changing which side of $0.5$ each prediction falls on.

| Model columns | Role in the ensemble pool |
| --- | --- |
| `m0` … `m5` | Independent classifiers ordered from underconfident ($\kappa_0 = 0.5$) to strongly overconfident ($\kappa_5 = 2.5$). |

**Bayes-optimal fusion rule**

Inverting each temperature multiplier $\kappa_m$ restores calibrated log-likelihood ratios before summation:

$$
q^\star(\mathbf{p}) = \sigma\!\left(\sum_{m=1}^{K} \frac{\operatorname{logit}(p_m)}{\kappa_m}\right),
$$

with exact tail-censored likelihood ratios at the numerical clipping boundary whenever $\gamma < 1$. While `miscalibration` declares `log_loss` as its primary metric in metadata, the diagnostic profile below reports Brier loss for consistency across the catalog.

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/miscalibration.png" alt="Logit Miscalibration diagnostic figure">
  <figcaption markdown="1">**Left:** Reliability curves show underconfident (κ < 1) and overconfident (κ > 1) models whose binary argmax decisions remain identical. **Middle:** Held-out Brier loss for the best single model selected on the fitting split, simple averaging, Top-N, Caruana selection, logistic stacking, gradient-boosted stacking, and the Bayes oracle. **Right:** Sweeping `temperature_range` shows how each reference baseline tracks or diverges from the Bayes oracle. Evaluated on 1,024 fit / 1,024 test instances (seed 1729).</figcaption>
</figure>

| Method | Models used | Test Brier ↓ | Excess over Oracle |
| --- | ---: | ---: | ---: |
| Best single (m1) | `1 / 6` | `0.2724` | `+0.2197` |
| Simple average | `6 / 6` | `0.1859` | `+0.1333` |
| Top-N (Brier) | `4 / 6` | `0.1899` | `+0.1372` |
| Caruana (Brier) | `5 / 6` | `0.1785` | `+0.1259` |
| Stacking LR | `6 / 6` | `0.0665` | `+0.0139` |
| Stacking GBDT | `6 / 6` | `0.0735` | `+0.0209` |
| Bayes oracle | `6 / 6` | `0.0526` | — |

## Controlled Interventions

Set `temperature_range=0.0` to obtain a perfectly calibrated control with identical underlying decisions, then increase it toward `1.0` to isolate the cost of confidence mismatch under both Brier loss and log-loss.

```python
from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.methods.averaging import SimpleAverage, TopN
from fusionbench.methods.stacking import StackingLR

baselines = [SimpleAverage(), TopN(metric="brier"), StackingLR(c_value=1.0)]

default_bank = generate_dataset("miscalibration", n_per_split=1_024, seed=1729)
variant_bank = generate_dataset("miscalibration", n_per_split=1_024, seed=1729, temperature_range=0.0)

for label, ds in [("Default", default_bank), ("Calibrated control (temperature_range=0.0)", variant_bank)]:
    res = evaluate_dataset(ds, baselines)
    print(f"=== {label} ===")
    print(res[["method", "fit_brier", "test_brier", "test_log_loss"]].to_string(index=False))
```

| Parameter | Default | Role | Effect |
| --- | --- | --- | --- |
| `temperature_range` | `1.0` | **Primary** | Exponent in [0, 1] applied to the evenly spaced logit multipliers on [0.5, 2.5]. Setting 0.0 yields calibrated models. |
| `k` | `6` | **Primary** | Number of base models in the pool (positive integer). |
| `accuracy` | `0.78` | Secondary | Target classification accuracy of each base detector on the binary condition it observes. |
| `oracle_version` | `'v1'` | Secondary | Oracle inversion version. `"v1"` preserves published reference v1 early clipping when `temperature_range=1.0`; `"v2"` inverts temperature before handling detector clipping limits for every `temperature_range`. |

??? note "API reference & reproducibility details"
    - **Scenario ID:** `miscalibration`
    - **Default tensor shape:** `(n_per_split, 6, 2)` · primary metric `log_loss`
    - **Column identifiers (`model_ids`):** `m0`, `m1`, `m2`, `m3`, `m4`, `m5`
    - **Taxonomy tags:** group `evidence_calibration` · Operational stress.
    - **Packaged offline reference:** `load_reference_dataset("miscalibration")` (128 fit / 128 test rows, seed `1729`, archive `reference-v1` — see [Reference Provenance](../reference-provenance.md)).
    - **Implementation:** [fusionbench/scenarios/calibration.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/calibration.py)

