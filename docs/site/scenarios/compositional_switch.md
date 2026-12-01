# Compositional Min-Max

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">compositional_switch</span>
  <span class="fb-badge">Structured Rules</span>
  <span class="fb-badge">6 base models · Binary (2 classes)</span>
  <span class="fb-badge fb-badge--oracle">Exact Bayes oracle</span>
</div>

<p class="fb-lead" markdown="1">Planted lattice rule $\max(\min(p_A, p_B), \min(p_C, p_D))$ among anonymous scores.</p>

Provides a direct probe of compositional lattice discovery (alternating `min` and `max`) in anonymous score space, paired with a matched additive logit control on identical inputs (`law="logit"`). Half of the instances are drawn from extreme corner configurations where individual operands govern the output, isolating whether search can assemble all four roles into the right nested tree.

## Generative Model & Bayes Oracle

Six anonymous columns $p_0, \dots, p_5$ are drawn with probability `corner_probability` $= 0.5$ from extreme corners $\{1/64,\, 63/64\}$ and otherwise uniformly from $\{1/64, \dots, 63/64\}$. Four hidden roles $(A, B, C, D)$ selected by `role_seed` define the conditional label probability:

$$
q^\star(\mathbf{p}) = \begin{cases}
  \max\!\bigl(\min(p_A, p_B),\; \min(p_C, p_D)\bigr) & \text{if } \text{law} = \text{"composition"}, \\
  \sigma\!\bigl(0.2 + 0.7\operatorname{logit}(p_A) + 0.7\operatorname{logit}(p_B)\bigr) & \text{if } \text{law} = \text{"logit"}.
\end{cases}
$$

| Model columns | Role in the ensemble pool |
| --- | --- |
| `p0` … `p5` | Six anonymous score columns: four active lattice operands $(A, B, C, D)$ and two distractors. |

**Bayes-optimal fusion rule**

Evaluates $\max(\min(p_A, p_B), \min(p_C, p_D))$ under `law="composition"` or the paired additive logit
formula under `law="logit"`.

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/compositional_switch.png" alt="Compositional Min-Max diagnostic figure">
  <figcaption markdown="1">**Left:** Each point maps a test case to its two pairwise minima; color tracks whichever branch achieves the higher floor. **Middle:** Held-out Brier loss for the best single model selected on the fitting split, simple averaging, Top-N, Caruana selection, logistic stacking, gradient-boosted stacking, and the Bayes oracle. **Right:** Sweeping `corner_probability` shows how each reference baseline tracks or diverges from the Bayes oracle. Evaluated on 1,024 fit / 1,024 test instances (seed 1729).</figcaption>
</figure>

| Method | Models used | Test Brier ↓ | Excess over Oracle |
| --- | ---: | ---: | ---: |
| Best single (p1) | `1 / 6` | `0.6001` | `+0.3950` |
| Simple average | `6 / 6` | `0.4056` | `+0.2005` |
| Top-N (Brier) | `4 / 6` | `0.3460` | `+0.1408` |
| Caruana (Brier) | `4 / 6` | `0.3459` | `+0.1408` |
| Stacking LR | `6 / 6` | `0.3190` | `+0.1138` |
| Stacking GBDT | `6 / 6` | `0.2304` | `+0.0253` |
| Bayes oracle | `6 / 6` | `0.2052` | — |

## Controlled Interventions

Toggle `law` between `"composition"` and `"logit"` at the same `seed` to compare compositional and linear methods on the exact same inputs; vary `corner_probability` to control how often decisive corner combinations occur.

```python
from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.methods.averaging import SimpleAverage, TopN
from fusionbench.methods.stacking import StackingLR

baselines = [SimpleAverage(), TopN(metric="brier"), StackingLR(c_value=1.0)]

default_bank = generate_dataset("compositional_switch", n_per_split=1_024, seed=1729)
variant_bank = generate_dataset("compositional_switch", n_per_split=1_024, seed=1729, law='logit')

for label, ds in [("Default", default_bank), ("Paired additive logit control (law='logit')", variant_bank)]:
    res = evaluate_dataset(ds, baselines)
    print(f"=== {label} ===")
    print(res[["method", "fit_brier", "test_brier"]].to_string(index=False))
```

| Parameter | Default | Role | Effect |
| --- | --- | --- | --- |
| `law` | `'composition'` | **Primary** | Conditional label rule, either `"composition"` (min/max formula) or `"logit"` (additive logit control) on identical inputs. |
| `corner_probability` | `0.5` | **Primary** | Probability in [0, 1] of drawing from extreme corner scores rather than the interior grid. |
| `role_seed` | `0` | Secondary | Seed governing the anonymous assignment of columns to active roles, independent of the data sampling seed. |

??? note "API reference & reproducibility details"
    - **Scenario ID:** `compositional_switch`
    - **Default tensor shape:** `(n_per_split, 6, 2)` · primary metric `brier`
    - **Column identifiers (`model_ids`):** `p0`, `p1`, `p2`, `p3`, `p4`, `p5`
    - **Taxonomy tags:** group `structured_rules` · Capability probe.
    - **Packaged offline reference:** `load_reference_dataset("compositional_switch")` (128 fit / 128 test rows, seed `1729`, archive `reference-v1` — see [Reference Provenance](../reference-provenance.md)).
    - **Implementation:** [fusionbench/scenarios/compositional_switch.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/compositional_switch.py)

