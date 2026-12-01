# Close-to-Cutoff Switch

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">native_close_switch</span>
  <span class="fb-badge">Structured Rules</span>
  <span class="fb-badge">6 base models · Binary (2 classes)</span>
  <span class="fb-badge fb-badge--oracle">Exact Bayes oracle</span>
</div>

<p class="fb-lead" markdown="1">Reversed confidence switch selecting whichever of two anonymous models lies closer to $37/64$.</p>

Paired companion to `native_switch` on the exact same anonymous six-column score space, reversing the switching direction and shifting the cutoff to $37/64 \approx 0.5781$. Instead of trusting the more extreme opinion, the label follows the more conservative score closer to the cutoff, testing whether a method can learn *both* switching polarities rather than relying on an extreme confidence heuristic.

## Generative Model & Bayes Oracle

Identical grid of six columns and `role_seed` assignment to `native_switch`, with cutoff threshold $\tau = 37/64 \approx 0.5781$, interpolation weight $\lambda = \text{mixing}$, and reversed selection rule:

$$
f_{\text{close}}(a, b) = \begin{cases}
  a & \text{if } |a - \tau| \le |b - \tau|, \\
  b & \text{otherwise,}
\end{cases}
\qquad
q^\star(\mathbf{p}) = (1 - \lambda)\, f_{\text{close}}(p_A, p_B) + \lambda\, \sigma\!\bigl(0.2 + 0.7\operatorname{logit}(p_A) + 0.7\operatorname{logit}(p_B)\bigr).
$$

| Model columns | Role in the ensemble pool |
| --- | --- |
| `p0` … `p5` | Six anonymous score columns: two hidden switch operands $(A, B)$ plus four pure distractors. |

**Bayes-optimal fusion rule**

Exact conditional probability $q^\star(\mathbf{p})$ above, equalling $f_{\text{close}}(p_A, p_B)$ at `mixing=0.0`.

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/native_close_switch.png" alt="Close-to-Cutoff Switch diagnostic figure">
  <figcaption markdown="1">**Left:** Exact conditional surface with cutoff τ = 37/64 and switching boundaries |A − τ| = |B − τ| (white dashed). **Middle:** Held-out Brier loss for the best single model selected on the fitting split, simple averaging, Top-N, Caruana selection, logistic stacking, gradient-boosted stacking, and the Bayes oracle. **Right:** Sweeping `mixing` shows how each reference baseline tracks or diverges from the Bayes oracle. Evaluated on 1,024 fit / 1,024 test instances (seed 1729).</figcaption>
</figure>

| Method | Models used | Test Brier ↓ | Excess over Oracle |
| --- | ---: | ---: | ---: |
| Best single (p0) | `1 / 6` | `0.5719` | `+0.1687` |
| Simple average | `6 / 6` | `0.4945` | `+0.0913` |
| Top-N (Brier) | `2 / 6` | `0.5001` | `+0.0969` |
| Caruana (Brier) | `6 / 6` | `0.4878` | `+0.0846` |
| Stacking LR | `6 / 6` | `0.4719` | `+0.0687` |
| Stacking GBDT | `6 / 6` | `0.4389` | `+0.0356` |
| Bayes oracle | `6 / 6` | `0.4032` | — |

## Controlled Interventions

Evaluate alongside `native_switch` at the same `seed` and `role_seed`: both tasks share identical base inputs, cleanly separating operator direction coverage from feature selection.

```python
from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.methods.averaging import SimpleAverage, TopN
from fusionbench.methods.stacking import StackingLR

baselines = [SimpleAverage(), TopN(metric="brier"), StackingLR(c_value=1.0)]

default_bank = generate_dataset("native_close_switch", n_per_split=1_024, seed=1729)
variant_bank = generate_dataset("native_close_switch", n_per_split=1_024, seed=1729, mixing=1.0)

for label, ds in [("Default", default_bank), ("Additive logit control (mixing=1.0)", variant_bank)]:
    res = evaluate_dataset(ds, baselines)
    print(f"=== {label} ===")
    print(res[["method", "fit_brier", "test_brier"]].to_string(index=False))
```

| Parameter | Default | Role | Effect |
| --- | --- | --- | --- |
| `mixing` | `0.0` | **Primary** | Interpolation weight in [0, 1] between the pure switch rule (0.0) and an additive logit control (1.0). |
| `material_fraction` | `None` | **Primary** | Target share of instances where the two active operands differ by at least 0.25, in [0, 1]. `None` uses the uniform grid. |
| `role_seed` | `0` | Secondary | Seed governing the anonymous assignment of columns to active roles, independent of the data sampling seed. |

??? note "API reference & reproducibility details"
    - **Scenario ID:** `native_close_switch`
    - **Default tensor shape:** `(n_per_split, 6, 2)` · primary metric `brier`
    - **Column identifiers (`model_ids`):** `p0`, `p1`, `p2`, `p3`, `p4`, `p5`
    - **Taxonomy tags:** group `structured_rules` · Capability probe.
    - **Packaged offline reference:** `load_reference_dataset("native_close_switch")` (128 fit / 128 test rows, seed `1729`, archive `reference-v1` — see [Reference Provenance](../reference-provenance.md)).
    - **Implementation:** [fusionbench/scenarios/native_switch.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/native_switch.py)

