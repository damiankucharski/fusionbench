# Prior Shift

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">prior_shift</span>
  <span class="fb-badge">Transfer & Shift</span>
  <span class="fb-badge">6 base models · Binary (2 classes)</span>
  <span class="fb-badge fb-badge--oracle">Exact Bayes oracle</span>
</div>

<p class="fb-lead" markdown="1">Pure label shift where class conditional base model outputs stay invariant while positive prevalence drops from 50% to 10%.</p>

Isolates pure label shift (prior shift) cleanly from covariate shift or shortcut reversal. All six base models retain identical class conditional likelihoods $\Pr(\mathbf{p} \mid Y)$ across splits, yet positive prevalence moves from balanced fitting data ($\pi_{\text{fit}} = 0.50$) to rare event deployment ($\pi_{\text{test}} = 0.10$). Because every base model remains calibrated to the training prior, any fusion method fitted solely on source labels inherits an unadapted intercept: its ranking (precision and recall order) remains near optimal, yet its predicted probabilities overestimate positive risk systematically on the held-out split.

## Generative Model & Bayes Oracle

In each split, draw $Y \sim \operatorname{Bernoulli}(\pi_{\text{split}})$ with $\pi_{\text{fit}} = 0.50$ on the fitting split and $\pi_{\text{test}} = 0.10$ on the test split. Set $s = \Phi^{-1}(\text{accuracy})$ and $\ell_{\text{fit}} = \log(\pi_{\text{fit}} / (1 - \pi_{\text{fit}}))$. Draw independent scores $t_m = (2Y - 1)s + \varepsilon_m$ with $\varepsilon_m \sim \mathcal{N}(0, 1)$. Frozen base models report probabilities calibrated to the source prior:

$$
\ell_m = \ell_{\text{fit}} + 2 s t_m, \qquad p_m(1) = \sigma(\ell_m).
$$

| Model columns | Role in the ensemble pool |
| --- | --- |
| `model_0` … `model_5` | Six exchangeable binary models ($78\%$ balanced accuracy) with invariant class conditional distributions, frozen at the source prior $\pi_{\text{fit}} = 0.50$. |

**Bayes-optimal fusion rule**

Given the split prior $\pi_{\text{split}}$ and recovered logits $\ell_m = \log p_m(1) - \log p_m(0)$, the exact split Bayes posterior combines the invariant sum of log likelihood ratios with the true split prior logit:

$$
\operatorname{logit}\bigl(q^\star_{\text{split}}(\mathbf{p})\bigr) = \operatorname{logit}(\pi_{\text{split}}) + \sum_{m=0}^{K-1} (\ell_m - \ell_{\text{fit}}).
$$

Any source fitted combiner without target prior adaptation incurs an irreducible calibration gap equal to the shift $\operatorname{logit}(\pi_{\text{test}}) - \operatorname{logit}(\pi_{\text{fit}})$.

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/prior_shift.png" alt="Prior Shift diagnostic figure">
  <figcaption markdown="1">**Left:** A logistic stacker fitted on balanced source data stays calibrated on fit yet overestimates positive probabilities on the rare test split, whereas the split Bayes oracle stays on the diagonal. **Middle:** Hollow circles show fit Brier and filled circles show test Brier for each baseline and the split Bayes oracle, exposing reversal between training and test. **Right:** Sweeping `test_prevalence` shows how each reference baseline tracks or diverges from the Bayes oracle. Evaluated on 1,024 fit / 1,024 test instances (seed 1729).</figcaption>
</figure>

| Method | Models used | Fit Brier ↓ | Test Brier ↓ | Shift Δ (Test − Fit) |
| --- | ---: | ---: | ---: | ---: |
| Best single (model_0) | `1 / 6` | `0.2680` | `0.2873` | `+0.0193` |
| Simple average | `6 / 6` | `0.1974` | `0.2090` | `+0.0116` |
| Top-N (Brier) | `6 / 6` | `0.1974` | `0.2090` | `+0.0116` |
| Caruana (Brier) | `6 / 6` | `0.1960` | `0.2086` | `+0.0126` |
| Stacking LR | `6 / 6` | `0.0340` | `0.0515` | `+0.0175` |
| Stacking GBDT | `6 / 6` | `0.0202` | `0.0719` | `+0.0518` |
| Bayes oracle | `6 / 6` | `0.0356` | `0.0269` | `-0.0087` |

## Controlled Interventions

Set `test_prevalence=0.50` to eliminate prior shift as a stationary control, then decrease `test_prevalence` toward `0.03` to trace how calibration error and Brier loss grow under pure label shift.

```python
from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.methods.averaging import SimpleAverage, TopN
from fusionbench.methods.stacking import StackingLR

baselines = [SimpleAverage(), TopN(metric="brier"), StackingLR(c_value=1.0)]

default_bank = generate_dataset("prior_shift", n_per_split=1_024, seed=1729)
variant_bank = generate_dataset("prior_shift", n_per_split=1_024, seed=1729, test_prevalence=0.5)

for label, ds in [("Default", default_bank), ("Stationary prevalence control (test_prevalence=0.50)", variant_bank)]:
    res = evaluate_dataset(ds, baselines)
    print(f"=== {label} ===")
    print(res[["method", "fit_brier", "test_brier"]].to_string(index=False))
```

| Parameter | Default | Role | Effect |
| --- | --- | --- | --- |
| `test_prevalence` | `0.1` | **Primary** | Positive class prevalence in (0, 1) on the held-out test split. |
| `fit_prevalence` | `0.5` | **Primary** | Positive class prevalence in (0, 1) on the fitting split (also the calibration prior of the frozen base models). |
| `accuracy` | `0.78` | **Primary** | Target classification accuracy of each base detector on the binary condition it observes. |
| `k` | `6` | Secondary | Number of base models in the pool (positive integer). |

??? note "API reference & reproducibility details"
    - **Scenario ID:** `prior_shift`
    - **Default tensor shape:** `(n_per_split, 6, 2)` · primary metric `brier`
    - **Column identifiers (`model_ids`):** `model_0`, `model_1`, `model_2`, `model_3`, `model_4`, `model_5`
    - **Taxonomy tags:** group `transfer_shift` · Operational stress.
    - **Packaged offline reference:** `load_reference_dataset("prior_shift")` (128 fit / 128 test rows, seed `1729`, archive `reference-v7` — see [Reference Provenance](../reference-provenance.md)).
    - **Implementation:** [fusionbench/scenarios/prior_shift.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/prior_shift.py)

