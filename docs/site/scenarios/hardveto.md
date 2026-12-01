# Hard Veto

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">hardveto</span>
  <span class="fb-badge">Structured Rules</span>
  <span class="fb-badge">6 base models · Binary (2 classes)</span>
  <span class="fb-badge fb-badge--oracle">Exact Bayes oracle</span>
</div>

<p class="fb-lead" markdown="1">Conjunctive label ($Y = \text{presence} \land \text{safe}$) requiring a veto gate over false alarms.</p>

Isolates multiplicative conjunction between two distinct groups of detectors: three models detect signal presence and three detect whether the case is safe. A high presence score must be vetoed whenever safety fails. Because linear averaging trades high presence off against low safety, it predicts roughly 0.5 on unsafe alarms where the true probability is near zero; min-like or multiplicative gates recover the veto.

## Generative Model & Bayes Oracle

Draw independent latent bits $A, B \sim \operatorname{Bernoulli}(0.5)$ representing presence ($A$) and safety ($B$), and set $Y = A \land B$. Each condition is observed by `rep` $= 3$ conditionally independent calibrated Gaussian detectors: $p_{A,i}$ with `acc_detect` $= 0.85$ and $p_{B,i}$ with `acc_veto` $= 0.88$. Optional `positive_prevalence` and `decisive_fraction` reweight the Boolean pattern prior.

| Model columns | Role in the ensemble pool |
| --- | --- |
| `detect0` … `detect2` | Replicate detectors observing the latent presence condition $A$ ($85\%$ accuracy). |
| `veto0` … `veto2` | Replicate detectors observing the latent safety condition $B$ ($88\%$ accuracy). |

!!! info "Decisive instance definition"
    Negative instance where presence holds but safety fails ($A = 1,\; B = 0$).

**Bayes-optimal fusion rule**

Aggregate the replicate detectors of each condition via log-odds summation to form $\hat{p}_A$ and $\hat{p}_B$; under the default prior of independent bits, the Bayes posterior is their product:

$$
q^\star(\mathbf{p}) = \hat{p}_A \cdot \hat{p}_B,
\qquad \hat{p}_A = \sigma\!\left(\sum_{i=1}^{\text{rep}} \operatorname{logit}(p_{A,i})\right),
\quad \hat{p}_B = \sigma\!\left(\sum_{i=1}^{\text{rep}} \operatorname{logit}(p_{B,i})\right).
$$

When prevalence or decisive fraction controls are active, the oracle integrates detector likelihoods over the reweighted Boolean state prior.

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/hardveto.png" alt="Hard Veto diagnostic figure">
  <figcaption markdown="1">**Left:** The lower-right veto zone shows high presence overridden by failed safety, where averaging predicts ~0.5. **Middle:** Held-out Brier loss for the best single model selected on the fitting split, simple averaging, Top-N, Caruana selection, logistic stacking, gradient-boosted stacking, and the Bayes oracle. **Right:** Sweeping `decisive_fraction` shows how each reference baseline tracks or diverges from the Bayes oracle. Evaluated on 1,024 fit / 1,024 test instances (seed 1729).</figcaption>
</figure>

| Method | Models used | Test Brier ↓ | Excess over Oracle |
| --- | ---: | ---: | ---: |
| Best single (detect1) | `1 / 6` | `0.4790` | `+0.4289` |
| Simple average | `6 / 6` | `0.3144` | `+0.2643` |
| Top-N (Brier) | `6 / 6` | `0.3144` | `+0.2643` |
| Caruana (Brier) | `6 / 6` | `0.3150` | `+0.2649` |
| Stacking LR | `6 / 6` | `0.0845` | `+0.0344` |
| Stacking GBDT | `6 / 6` | `0.0629` | `+0.0128` |
| Bayes oracle | `6 / 6` | `0.0501` | — |

## Controlled Interventions

Increase `decisive_fraction` (for example, to `0.80`) to concentrate negative examples on unsafe false alarms ($A=1, B=0$), sharply exposing any fusion method that lacks a conjunctive veto.

```python
from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.methods.averaging import SimpleAverage, TopN
from fusionbench.methods.stacking import StackingLR

baselines = [SimpleAverage(), TopN(metric="brier"), StackingLR(c_value=1.0)]

default_bank = generate_dataset("hardveto", n_per_split=1_024, seed=1729)
variant_bank = generate_dataset("hardveto", n_per_split=1_024, seed=1729, decisive_fraction=0.8)

for label, ds in [("Default", default_bank), ("Veto-heavy negatives (decisive_fraction=0.8)", variant_bank)]:
    res = evaluate_dataset(ds, baselines)
    print(f"=== {label} ===")
    print(res[["method", "fit_brier", "test_brier"]].to_string(index=False))
```

| Parameter | Default | Role | Effect |
| --- | --- | --- | --- |
| `decisive_fraction` | `None` | **Primary** | Target share of decisive instances within the eligible class, in [0, 1]. `None` preserves the natural conditional share. |
| `acc_veto` | `0.88` | **Primary** | Target accuracy of each safety detector. |
| `rep` | `3` | **Primary** | Number of independent replicate detectors assigned to each latent Boolean condition. |
| `positive_prevalence` | `None` | Secondary | Target prevalence of the positive class in [0, 1]. `None` preserves the natural prevalence under fair independent bits. |
| `acc_detect` | `0.85` | Secondary | Target accuracy of each presence detector. |

??? note "API reference & reproducibility details"
    - **Scenario ID:** `hardveto`
    - **Default tensor shape:** `(n_per_split, 6, 2)` · primary metric `macro_f1`
    - **Column identifiers (`model_ids`):** `detect0`, `detect1`, `detect2`, `veto0`, `veto1`, `veto2`
    - **Taxonomy tags:** group `structured_rules` · Capability probe.
    - **Packaged offline reference:** `load_reference_dataset("hardveto")` (128 fit / 128 test rows, seed `1729`, archive `reference-v1` — see [Reference Provenance](../reference-provenance.md)).
    - **Implementation:** [fusionbench/scenarios/gates.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/gates.py)

