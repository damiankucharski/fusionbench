# Deadweight Noise

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">deadweight</span>
  <span class="fb-badge">Pool Selection</span>
  <span class="fb-badge">10 base models · Binary (2 classes)</span>
  <span class="fb-badge fb-badge--oracle">Exact Bayes oracle</span>
</div>

<p class="fb-lead" markdown="1">Informative classifiers diluted by noise models independent of the label and centred near 0.5.</p>

Four models carry information about the label. Six independent noise models report scores centred on 0.5. Averaging all ten tends to dilute confidence. This scenario tests whether a method can identify the four informative columns from the fitting data.

## Generative Model & Bayes Oracle

Draw $Y \sim \operatorname{Bernoulli}(0.5)$. The first $K_{\text{good}} = \text{n_good}$ models follow the clipped Gaussian detector law with separation $s = \Phi^{-1}(\text{accuracy})$ (as in `committee`). The remaining $K_{\text{bad}} = \text{n_bad}$ models emit clipped Gaussian noise scores independent of $Y$:

$$
p_m = \operatorname{clip}(0.5 + 0.05\, Z_m,\; 10^{-6},\; 1 - 10^{-6}), \qquad Z_m \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, 1).
$$

| Model columns | Role in the ensemble pool |
| --- | --- |
| `good0` … `good3` | Binary classifiers with independent errors ($82\%$ accuracy). |
| `bad0` … `bad5` | Noise models independent of $Y$, clustered tightly around $0.5$. |

**Bayes-optimal fusion rule**

Noise scores have the same distribution in both classes. Their likelihood ratios are one, even when a score differs from 0.5. For each informative score use the [committee log likelihood ratio](committee.md) $\ell_s(p)$, equal to the logit in the interior and a Gaussian tail log ratio at a clipping limit.

$$
q^\star(\mathbf p)=\sigma\!\left(\sum_{m=1}^{K_{\text{good}}} \ell_s(p_m)\right).
$$

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/deadweight.png" alt="Deadweight Noise diagnostic figure">
  <figcaption markdown="1">**Left:** Each point is one base model (fit vs. test Brier loss); informative models separate cleanly from the noise cloud. **Middle:** Held-out Brier loss for the best single model selected on the fitting split, simple averaging, Top-N, Caruana selection, logistic stacking, gradient-boosted stacking, and the Bayes oracle. **Right:** Nested paired pools over `n_bad` keep labels and shared provider columns fixed across every prefix size, isolating pool scaling relative to the Bayes oracle. Evaluated on 1,024 fit / 1,024 test instances (seed 1729).</figcaption>
</figure>

| Method | Models used | Test Brier ↓ | Excess over Oracle |
| --- | ---: | ---: | ---: |
| Best single (good1) | `1 / 10` | `0.2399` | `+0.1837` |
| Simple average | `10 / 10` | `0.3288` | `+0.2726` |
| Top-N (Brier) | `4 / 10` | `0.1621` | `+0.1060` |
| Caruana (Brier) | `4 / 10` | `0.1624` | `+0.1062` |
| Stacking LR | `10 / 10` | `0.0587` | `+0.0025` |
| Stacking GBDT | `10 / 10` | `0.0655` | `+0.0093` |
| Bayes oracle | `4 / 10` | `0.0562` | — |

## Controlled Interventions

Hold `n_good=4` fixed and sweep `n_bad` from `0` to `24` to measure how rapidly unweighted averaging degrades while sparse or learned selectors remain close to the oracle floor.

```python
from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.methods.averaging import SimpleAverage, TopN
from fusionbench.methods.stacking import StackingLR

baselines = [SimpleAverage(), TopN(metric="brier"), StackingLR(c_value=1.0)]

default_bank = generate_dataset("deadweight", n_per_split=1_024, seed=1729)
variant_bank = generate_dataset("deadweight", n_per_split=1_024, seed=1729, n_bad=0)

for label, ds in [("Default", default_bank), ("Clean pool (n_bad=0)", variant_bank)]:
    res = evaluate_dataset(ds, baselines)
    print(f"=== {label} ===")
    print(res[["method", "fit_brier", "test_brier"]].to_string(index=False))
```

| Parameter | Default | Role | Effect |
| --- | --- | --- | --- |
| `n_bad` | `6` | **Primary** | Number of independent noise models (integer ≥ 0). |
| `n_good` | `4` | **Primary** | Number of informative models (integer ≥ 0). The sum of `n_good` and `n_bad` must be positive. |
| `accuracy` | `0.82` | Secondary | Accuracy on the binary condition each detector observes, in [0.5, 1). |

??? note "API reference & reproducibility details"
    - **Scenario ID:** `deadweight`
    - **Default tensor shape:** `(n_per_split, 10, 2)` · primary metric `macro_f1`
    - **Column identifiers (`model_ids`):** `good0`, `good1`, `good2`, `good3`, `bad0`, `bad1`, `bad2`, `bad3`, …, `bad5`
    - **Taxonomy tags:** group `pool_selection` · Operational stress.
    - **Packaged offline reference:** `load_reference_dataset("deadweight")` (128 fit / 128 test rows, seed `1729`, archive `reference-v8` — see [Reference Provenance](../reference-provenance.md)).
    - **Implementation:** [fusionbench/scenarios/committee.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/committee.py)

