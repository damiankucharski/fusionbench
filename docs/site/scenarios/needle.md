# Needle in a Haystack

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">needle</span>
  <span class="fb-badge">Pool Selection</span>
  <span class="fb-badge">100 base models · Binary (2 classes)</span>
  <span class="fb-badge fb-badge--oracle">Exact Bayes oracle</span>
</div>

<p class="fb-lead" markdown="1">Three informative classifiers buried inside 97 noise distractors.</p>

Only three of the 100 columns carry information about the label. With a small fitting sample, one of the 97 noise models may look predictive by chance. Compare which columns a method selects across seeds and whether those selections help on the test split.

## Generative Model & Bayes Oracle

Identical generative law to `deadweight`, scaled to a wide pool with $K_{\text{good}} = 3$ clipped Gaussian detectors ($\text{accuracy} = 0.80$) and $K_{\text{bad}} = 97$ noise models independent of $Y$, where $p_m = \operatorname{clip}(0.5 + 0.05\, Z_m, 10^{-6}, 1 - 10^{-6})$ with $Z_m \sim \mathcal{N}(0, 1)$.

| Model columns | Role in the ensemble pool |
| --- | --- |
| `good0` … `good2` | Three conditionally independent models ($80\%$ accuracy). |
| `bad0` … `bad96` | Ninety-seven noise distractors independent of $Y$. |

**Bayes-optimal fusion rule**

Only the informative columns contribute evidence. For each one use the [committee log likelihood ratio](committee.md) $\ell_s(p)$, equal to the logit in the interior and a Gaussian tail log ratio at a clipping limit.

$$
q^\star(\mathbf p)=\sigma\!\left(\sum_{m=1}^{K_{\text{good}}} \ell_s(p_m)\right).
$$

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/needle.png" alt="Needle in a Haystack diagnostic figure">
  <figcaption markdown="1">**Left:** Each point is one base model (fit vs. test Brier loss); informative models separate cleanly from the noise cloud. **Middle:** Held-out Brier loss for the best single model selected on the fitting split, simple averaging, Top-N, Caruana selection, logistic stacking, gradient-boosted stacking, and the Bayes oracle. **Right:** Nested paired pools over `n_bad` keep labels and shared provider columns fixed across every prefix size, isolating pool scaling relative to the Bayes oracle. Evaluated on 1,024 fit / 1,024 test instances (seed 1729).</figcaption>
</figure>

| Method | Models used | Test Brier ↓ | Excess over Oracle |
| --- | ---: | ---: | ---: |
| Best single (good1) | `1 / 100` | `0.2794` | `+0.1707` |
| Simple average | `100 / 100` | `0.4877` | `+0.3790` |
| Top-N (Brier) | `3 / 100` | `0.1984` | `+0.0898` |
| Caruana (Brier) | `3 / 100` | `0.1992` | `+0.0905` |
| Stacking LR | `100 / 100` | `0.1669` | `+0.0582` |
| Stacking GBDT | `100 / 100` | `0.1299` | `+0.0213` |
| Bayes oracle | `3 / 100` | `0.1087` | — |

## Controlled Interventions

Fix `n_good=3` and vary either `n_bad` (pool width) or `n_per_split` (fitting sample size) to quantify the regime where dense stacking starts overfitting distractors. Always ignore model IDs during fitting.

```python
from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.methods.averaging import SimpleAverage, TopN
from fusionbench.methods.stacking import StackingLR

baselines = [SimpleAverage(), TopN(metric="brier"), StackingLR(c_value=1.0)]

default_bank = generate_dataset("needle", n_per_split=1_024, seed=1729)
variant_bank = generate_dataset("needle", n_per_split=1_024, seed=1729, n_bad=7)

for label, ds in [("Default", default_bank), ("Compact pool of 10 models (n_bad=7)", variant_bank)]:
    res = evaluate_dataset(ds, baselines)
    print(f"=== {label} ===")
    print(res[["method", "fit_brier", "test_brier"]].to_string(index=False))
```

| Parameter | Default | Role | Effect |
| --- | --- | --- | --- |
| `n_bad` | `97` | **Primary** | Number of independent noise models (integer ≥ 0). |
| `n_good` | `3` | **Primary** | Number of informative models (integer ≥ 0). The sum of `n_good` and `n_bad` must be positive. |
| `accuracy` | `0.8` | Secondary | Accuracy on the binary condition each detector observes, in [0.5, 1). |

??? note "API reference & reproducibility details"
    - **Scenario ID:** `needle`
    - **Default tensor shape:** `(n_per_split, 100, 2)` · primary metric `macro_f1`
    - **Column identifiers (`model_ids`):** `good0`, `good1`, `good2`, `bad0`, `bad1`, `bad2`, `bad3`, `bad4`, …, `bad96`
    - **Taxonomy tags:** group `pool_selection` · Operational stress.
    - **Packaged offline reference:** `load_reference_dataset("needle")` (128 fit / 128 test rows, seed `1729`, archive `reference-v8` — see [Reference Provenance](../reference-provenance.md)).
    - **Implementation:** [fusionbench/scenarios/committee.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/committee.py)

