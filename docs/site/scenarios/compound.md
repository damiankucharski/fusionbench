# Compound Gate

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">compound</span>
  <span class="fb-badge">Structured Rules</span>
  <span class="fb-badge">9 base models · Binary (2 classes)</span>
  <span class="fb-badge fb-badge--oracle">Exact Bayes oracle</span>
</div>

<p class="fb-lead" markdown="1">Mixed disjunction and veto $Y = (\text{core} \lor \text{rescue}) \land \text{safe}$ requiring nested structure.</p>

Evidence of a rescue matters most when the core condition is unlikely and safety is likely. Under the default prior, increasing the rescue probability by $\delta$ raises the final probability by $\delta(1-\hat p_{\text{core}})\hat p_{\text{safe}}$. A fixed weight on the rescue score cannot track this change.

## Generative Model & Bayes Oracle

Draw independent latent bits $C_{\text{core}}, C_{\text{rescue}}, C_{\text{safe}} \sim \operatorname{Bernoulli}(0.5)$ and set $Y = (C_{\text{core}} \lor C_{\text{rescue}}) \land C_{\text{safe}}$. Each condition is observed by `rep` $= 3$ independent clipped Gaussian detectors with accuracies $(0.78,\, 0.90,\, 0.90)$ respectively.

| Model columns | Role in the ensemble pool |
| --- | --- |
| `core0` … `core2` | Detectors for the core condition ($78\%$ accuracy). |
| `rescue0` … `rescue2` | Backup rescue detectors ($90\%$ accuracy). |
| `safe0` … `safe2` | Safety veto detectors ($90\%$ accuracy). |

!!! info "Decisive instance definition"
    Positive instance rescued solely by the backup condition ($C_{\text{core}} = 0,\; C_{\text{rescue}} = 1,\; C_{\text{safe}} = 1$).

**Bayes-optimal fusion rule**

For each bit $j$, sum the [committee log likelihood ratios](committee.md) of its detectors. Each contribution $\ell_{s_j}$ equals the logit inside the clipping interval and uses the Gaussian tail probability at either endpoint. With independent fair bits, $\hat p_j=\sigma(\sum_i\ell_{s_j}(p_{j,i}))$.

Under the default prior, safety must hold and at least one of the other bits must be active.

$$
q^\star(\mathbf p)=\big[1-(1-\hat p_{\text{core}})(1-\hat p_{\text{rescue}})\big]\hat p_{\text{safe}}.
$$

Changing `positive_prevalence` or `decisive_fraction` reweights the Boolean patterns. The oracle then sums the likelihoods of positive patterns under that prior and divides by the likelihood of all patterns.

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/compound.png" alt="Compound Gate diagnostic figure">
  <figcaption markdown="1">**Left:** Groups use estimated bits, each thresholded at 0.5. Compare the rescue cases with high and low estimated safety. **Middle:** Held-out Brier loss for the best single model selected on the fitting split, simple averaging, Top-N, Caruana selection, logistic stacking, gradient-boosted stacking, and the Bayes oracle. **Right:** Sweeping `decisive_fraction` shows how each reference baseline tracks or diverges from the Bayes oracle. Evaluated on 1,024 fit / 1,024 test instances (seed 1729).</figcaption>
</figure>

| Method | Models used | Test Brier ↓ | Excess over Oracle |
| --- | ---: | ---: | ---: |
| Best single (safe1) | `1 / 9` | `0.3373` | `+0.2951` |
| Simple average | `9 / 9` | `0.3026` | `+0.2604` |
| Top-N (Brier) | `4 / 9` | `0.2586` | `+0.2164` |
| Caruana (Brier) | `6 / 9` | `0.2421` | `+0.1999` |
| Stacking LR | `9 / 9` | `0.1262` | `+0.0840` |
| Stacking GBDT | `9 / 9` | `0.0726` | `+0.0304` |
| Bayes oracle | `9 / 9` | `0.0422` | — |

## Controlled Interventions

Vary `decisive_fraction` to control how often the rescue branch is decisive during fitting, while checking separately whether unsafe rescued cases are properly vetoed.

```python
from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.methods.averaging import SimpleAverage, TopN
from fusionbench.methods.stacking import StackingLR

baselines = [SimpleAverage(), TopN(metric="brier"), StackingLR(c_value=1.0)]

default_bank = generate_dataset("compound", n_per_split=1_024, seed=1729)
variant_bank = generate_dataset("compound", n_per_split=1_024, seed=1729, decisive_fraction=0.1)

for label, ds in [("Default", default_bank), ("Rare rescue cases (decisive_fraction=0.1)", variant_bank)]:
    res = evaluate_dataset(ds, baselines)
    print(f"=== {label} ===")
    print(res[["method", "fit_brier", "test_brier"]].to_string(index=False))
```

| Parameter | Default | Role | Effect |
| --- | --- | --- | --- |
| `decisive_fraction` | `None` | **Primary** | Target share of decisive instances within the eligible class, in [0, 1]. `None` preserves the natural conditional share. |
| `acc_rescue` | `0.9` | **Primary** | Target accuracy of detectors observing the rescue condition, in [0.5, 1). |
| `acc_safe` | `0.9` | **Primary** | Target accuracy of detectors observing the safety condition, in [0.5, 1). |
| `positive_prevalence` | `None` | Secondary | Target prevalence of the positive class in [0, 1]. `None` preserves the natural prevalence under fair independent bits. |
| `acc_core` | `0.78` | Secondary | Target accuracy of detectors observing the core condition, in [0.5, 1). |
| `rep` | `3` | Secondary | Number of independent detectors per latent condition (positive integer). |

??? note "API reference & reproducibility details"
    - **Scenario ID:** `compound`
    - **Default tensor shape:** `(n_per_split, 9, 2)` · primary metric `macro_f1`
    - **Column identifiers (`model_ids`):** `core0`, `core1`, `core2`, `rescue0`, `rescue1`, `rescue2`, `safe0`, `safe1`, …, `safe2`
    - **Taxonomy tags:** group `structured_rules` · Capability probe.
    - **Packaged offline reference:** `load_reference_dataset("compound")` (128 fit / 128 test rows, seed `1729`, archive `reference-v8` — see [Reference Provenance](../reference-provenance.md)).
    - **Implementation:** [fusionbench/scenarios/gates.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/gates.py)

