# Far-from-Cutoff Switch

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">native_switch</span>
  <span class="fb-badge">Structured Rules</span>
  <span class="fb-badge">6 base models · Binary (2 classes)</span>
  <span class="fb-badge fb-badge--oracle">Exact Bayes oracle</span>
</div>

<p class="fb-lead" markdown="1">Confidence switch selecting whichever of two anonymous models lies farther from $27/64$.</p>

Directly probes whether a fusion method can discover an exact piecewise switching operator hidden among four distractors, separating *search* difficulty from *expressivity* for threshold routing architectures (such as OKAPI's `FAR_THRESHOLD` node). Linear stacking can only fit a smooth monotone surface across the switching discontinuity.

## Generative Model & Bayes Oracle

Draw six anonymous scores $p_0, \dots, p_5 \stackrel{\text{i.i.d.}}{\sim} \operatorname{Uniform}\{1/64, \dots, 63/64\}$. Two hidden indices $(A, B)$ chosen by `role_seed` determine the positive class probability with cutoff threshold $\tau = 27/64 \approx 0.4219$ and interpolation weight $\lambda = \text{mixing}$ (default $0.0$):

$$
f_{\text{far}}(a, b) = \begin{cases}
  a & \text{if } |a - \tau| \ge |b - \tau|, \\
  b & \text{otherwise,}
\end{cases}
\qquad
q^\star(\mathbf{p}) = (1 - \lambda)\, f_{\text{far}}(p_A, p_B) + \lambda\, \sigma\!\bigl(0.2 + 0.7\operatorname{logit}(p_A) + 0.7\operatorname{logit}(p_B)\bigr).
$$

| Model columns | Role in the ensemble pool |
| --- | --- |
| `p0` … `p5` | Six anonymous score columns: two hidden switch operands $(A, B)$ plus four pure distractors. |

**Bayes-optimal fusion rule**

Exact conditional probability $q^\star(\mathbf{p})$ above; at `mixing=0.0`, it equals $f_{\text{far}}(p_A, p_B)$
exactly, attaining zero excess Brier for any method that recovers the exact switch and threshold.

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/native_switch.png" alt="Far-from-Cutoff Switch diagnostic figure">
  <figcaption markdown="1">**Left:** Exact conditional surface with cutoff τ = 27/64 and switching boundaries |A − τ| = |B − τ| (white dashed). **Middle:** Held-out Brier loss for the best single model selected on the fitting split, simple averaging, Top-N, Caruana selection, logistic stacking, gradient-boosted stacking, and the Bayes oracle. **Right:** Sweeping `mixing` shows how each reference baseline tracks or diverges from the Bayes oracle. Evaluated on 1,024 fit / 1,024 test instances (seed 1729).</figcaption>
</figure>

| Method | Models used | Test Brier ↓ | Excess over Oracle |
| --- | ---: | ---: | ---: |
| Best single (p5) | `1 / 6` | `0.4439` | `+0.1787` |
| Simple average | `6 / 6` | `0.4536` | `+0.1885` |
| Top-N (Brier) | `2 / 6` | `0.3528` | `+0.0877` |
| Caruana (Brier) | `2 / 6` | `0.3533` | `+0.0882` |
| Stacking LR | `6 / 6` | `0.3128` | `+0.0477` |
| Stacking GBDT | `6 / 6` | `0.2902` | `+0.0251` |
| Bayes oracle | `6 / 6` | `0.2651` | — |

## Controlled Interventions

Sweep `mixing` from `0.0` (pure discontinuous switch) to `1.0` (additive logit control) on identical inputs to watch the exact crossover between threshold switching methods and logistic stacking.

```python
from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.methods.averaging import SimpleAverage, TopN
from fusionbench.methods.stacking import StackingLR

baselines = [SimpleAverage(), TopN(metric="brier"), StackingLR(c_value=1.0)]

default_bank = generate_dataset("native_switch", n_per_split=1_024, seed=1729)
variant_bank = generate_dataset("native_switch", n_per_split=1_024, seed=1729, mixing=1.0)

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
    - **Scenario ID:** `native_switch`
    - **Default tensor shape:** `(n_per_split, 6, 2)` · primary metric `brier`
    - **Column identifiers (`model_ids`):** `p0`, `p1`, `p2`, `p3`, `p4`, `p5`
    - **Taxonomy tags:** group `structured_rules` · Capability probe.
    - **Packaged offline reference:** `load_reference_dataset("native_switch")` (128 fit / 128 test rows, seed `1729`, archive `reference-v1` — see [Reference Provenance](../reference-provenance.md)).
    - **Implementation:** [fusionbench/scenarios/native_switch.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/native_switch.py)

