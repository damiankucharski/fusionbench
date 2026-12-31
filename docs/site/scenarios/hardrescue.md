# Hard Rescue

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">hardrescue</span>
  <span class="fb-badge">Structured Rules</span>
  <span class="fb-badge">6 base models · Binary (2 classes)</span>
  <span class="fb-badge fb-badge--oracle">Exact Bayes oracle</span>
</div>

<p class="fb-lead" markdown="1">Disjunctive label ($Y = C_1 \lor \dots \lor C_d$) where a single firing condition suffices.</p>

One trigger suffices for a positive label. Averaging the detector scores can dilute the signal from an active trigger. Compare how often a fusion method misses positives when a single trigger fires and when several fire together.

## Generative Model & Bayes Oracle

Draw $d = \text{n_detect}$ independent latent bits $C_1, \dots, C_d \sim \operatorname{Bernoulli}(0.5)$ and set $Y = \bigvee_{j=1}^{d} C_j$. Each condition $C_j$ is observed by `rep` $= 2$ conditionally independent clipped Gaussian detectors $p_{j,i}$ of accuracy $0.88$.

| Model columns | Role in the ensemble pool |
| --- | --- |
| `c0_d0`, `c0_d1` | Replicate detectors for latent trigger condition $C_1$. |
| `c1_d0`, `c1_d1` | Replicate detectors for latent trigger condition $C_2$. |
| `c2_d0`, `c2_d1` | Replicate detectors for latent trigger condition $C_3$. |

!!! info "Decisive instance definition"
    Positive instance triggered by exactly one active condition ($\sum_{j=1}^{d} C_j = 1$).

**Bayes-optimal fusion rule**

For each bit $j$, sum the [committee log likelihood ratios](committee.md) of its detectors. Each contribution $\ell_{s_j}$ equals the logit inside the clipping interval and uses the Gaussian tail probability at either endpoint. With independent fair bits, $\hat p_j=\sigma(\sum_i\ell_{s_j}(p_{j,i}))$.

At least one condition must hold. Under the default prior the probability of a positive label is one minus the probability that all conditions fail.

$$
q^\star(\mathbf p)=1-\prod_{j=1}^d(1-\hat p_j).
$$

Changing `positive_prevalence` or `decisive_fraction` reweights the Boolean patterns. The oracle then sums the likelihoods of positive patterns under that prior and divides by the likelihood of all patterns.

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/hardrescue.png" alt="Hard Rescue diagnostic figure">
  <figcaption markdown="1">**Left:** This two-condition illustration holds any remaining condition probabilities at zero. With three uncertain conditions, all three enter the product above. **Middle:** Held-out Brier loss for the best single model selected on the fitting split, simple averaging, Top-N, Caruana selection, logistic stacking, gradient-boosted stacking, and the Bayes oracle. **Right:** Sweeping `decisive_fraction` shows how each reference baseline tracks or diverges from the Bayes oracle. Evaluated on 1,024 fit / 1,024 test instances (seed 1729).</figcaption>
</figure>

| Method | Models used | Test Brier ↓ | Excess over Oracle |
| --- | ---: | ---: | ---: |
| Best single (c0_d0) | `1 / 6` | `0.6633` | `+0.6144` |
| Simple average | `6 / 6` | `0.4169` | `+0.3680` |
| Top-N (Brier) | `6 / 6` | `0.4169` | `+0.3680` |
| Caruana (Brier) | `6 / 6` | `0.4209` | `+0.3720` |
| Stacking LR | `6 / 6` | `0.0686` | `+0.0197` |
| Stacking GBDT | `6 / 6` | `0.0556` | `+0.0067` |
| Bayes oracle | `6 / 6` | `0.0489` | — |

## Controlled Interventions

Increase `decisive_fraction` to produce more positives triggered by a single condition. Vary `n_detect` separately. Under independent fair bits the share of such positives is $d/(2^d-1)$, which decreases as the number of triggers grows.

```python
from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.methods.averaging import SimpleAverage, TopN
from fusionbench.methods.stacking import StackingLR

baselines = [SimpleAverage(), TopN(metric="brier"), StackingLR(c_value=1.0)]

default_bank = generate_dataset("hardrescue", n_per_split=1_024, seed=1729)
variant_bank = generate_dataset("hardrescue", n_per_split=1_024, seed=1729, decisive_fraction=0.8)

for label, ds in [("Default", default_bank), ("Single-condition positives (decisive_fraction=0.8)", variant_bank)]:
    res = evaluate_dataset(ds, baselines)
    print(f"=== {label} ===")
    print(res[["method", "fit_brier", "test_brier"]].to_string(index=False))
```

| Parameter | Default | Role | Effect |
| --- | --- | --- | --- |
| `decisive_fraction` | `None` | **Primary** | Target share of decisive instances within the eligible class, in [0, 1]. `None` preserves the natural conditional share. |
| `n_detect` | `3` | **Primary** | Number of alternative latent conditions that can trigger a positive label. |
| `positive_prevalence` | `None` | Secondary | Target prevalence of the positive class in [0, 1]. `None` preserves the natural prevalence under fair independent bits. |
| `accuracy` | `0.88` | Secondary | Target classification accuracy of each base detector on the binary condition it observes. |
| `rep` | `2` | Secondary | Number of independent replicate detectors assigned to each latent Boolean condition. |

??? note "API reference & reproducibility details"
    - **Scenario ID:** `hardrescue`
    - **Default tensor shape:** `(n_per_split, 6, 2)` · primary metric `macro_f1`
    - **Column identifiers (`model_ids`):** `c0_d0`, `c0_d1`, `c1_d0`, `c1_d1`, `c2_d0`, `c2_d1`
    - **Taxonomy tags:** group `structured_rules` · Capability probe.
    - **Packaged offline reference:** `load_reference_dataset("hardrescue")` (128 fit / 128 test rows, seed `1729`, archive `reference-v8` — see [Reference Provenance](../reference-provenance.md)).
    - **Implementation:** [fusionbench/scenarios/gates.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/gates.py)

