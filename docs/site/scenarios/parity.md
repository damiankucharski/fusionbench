# Parity / XOR

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">parity</span>
  <span class="fb-badge">Structured Rules</span>
  <span class="fb-badge">4 base models · Binary (2 classes)</span>
  <span class="fb-badge fb-badge--oracle">Exact Bayes oracle</span>
</div>

<p class="fb-lead" markdown="1">Non-monotone interaction $Y = C_1 \oplus C_2$ where every base model has zero marginal correlation with $Y$.</p>

An explicit boundary case that defeats *both* linear stacking and monotone ensemble operators (`mean`, `min`, `max`, weighted averages). Because the two latent bits are balanced and independent, every individual detector has 50% marginal accuracy on the target label: individual ranking (`Top-N`) is blind, and any monotone fusion function collapses near the 0.5 prior. Only non-monotone interaction models can solve it.

## Generative Model & Bayes Oracle

Draw independent bits $C_1, C_2 \sim \operatorname{Bernoulli}(0.5)$ and set $Y = C_1 \oplus C_2$ (exclusive OR). Each bit $j \in \{1, 2\}$ is observed by `rep` $= 2$ independent calibrated detectors $p_{j,i}$ (accuracy $0.92$ by default; $C_2$ can be weakened independently via `second_accuracy`).

| Model columns | Role in the ensemble pool |
| --- | --- |
| `c0_d0`, `c0_d1` | Replicate detectors for the first latent bit $C_1$. |
| `c1_d0`, `c1_d1` | Replicate detectors for the second latent bit $C_2$. |

**Bayes-optimal fusion rule**

Aggregate each bit's replicate detectors via $\hat{p}_j = \sigma\!\bigl(\sum_{i=1}^{\text{rep}} \operatorname{logit}(p_{j,i})\bigr)$. The exact XOR posterior is non-monotone in both arguments:

$$
q^\star(\mathbf{p}) = \hat{p}_1(1 - \hat{p}_2) + (1 - \hat{p}_1)\hat{p}_2.
$$

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/parity.png" alt="Parity / XOR diagnostic figure">
  <figcaption markdown="1">**Left:** The XOR saddle surface flips polarity along both axes, defeating every linear and monotone fusion operator. **Middle:** Held-out Brier loss for the best single model selected on the fitting split, simple averaging, Top-N, Caruana selection, logistic stacking, gradient-boosted stacking, and the Bayes oracle. **Right:** Sweeping `second_accuracy` shows how each reference baseline tracks or diverges from the Bayes oracle. Evaluated on 1,024 fit / 1,024 test instances (seed 1729).</figcaption>
</figure>

| Method | Models used | Test Brier ↓ | Excess over Oracle |
| --- | ---: | ---: | ---: |
| Best single (c1_d1) | `1 / 4` | `0.8743` | `+0.7941` |
| Simple average | `4 / 4` | `0.6523` | `+0.5721` |
| Top-N (Brier) | `4 / 4` | `0.6523` | `+0.5721` |
| Caruana (Brier) | `4 / 4` | `0.6563` | `+0.5761` |
| Stacking LR | `4 / 4` | `0.5024` | `+0.4222` |
| Stacking GBDT | `4 / 4` | `0.1128` | `+0.0326` |
| Bayes oracle | `4 / 4` | `0.0802` | — |

## Controlled Interventions

Degrade `second_accuracy` toward `0.5` to verify how cleanly a non-monotone combiner tracks the exact information ceiling (at `second_accuracy=0.5`, $Y$ becomes completely unpredictable regardless of $C_1$).

```python
from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.methods.averaging import SimpleAverage, TopN
from fusionbench.methods.stacking import StackingLR

baselines = [SimpleAverage(), TopN(metric="brier"), StackingLR(c_value=1.0)]

default_bank = generate_dataset("parity", n_per_split=1_024, seed=1729)
variant_bank = generate_dataset("parity", n_per_split=1_024, seed=1729, second_accuracy=0.55)

for label, ds in [("Default", default_bank), ("Weak second bit (second_accuracy=0.55)", variant_bank)]:
    res = evaluate_dataset(ds, baselines)
    print(f"=== {label} ===")
    print(res[["method", "fit_brier", "test_brier"]].to_string(index=False))
```

| Parameter | Default | Role | Effect |
| --- | --- | --- | --- |
| `second_accuracy` | `None` | **Primary** | Target accuracy of detectors for the second XOR bit in [0.5, 1). `None` matches `accuracy`. |
| `accuracy` | `0.92` | **Primary** | Target classification accuracy of each base detector on the binary condition it observes. |
| `rep` | `2` | Secondary | Number of independent replicate detectors assigned to each latent Boolean condition. |

??? note "API reference & reproducibility details"
    - **Scenario ID:** `parity`
    - **Default tensor shape:** `(n_per_split, 4, 2)` · primary metric `macro_f1`
    - **Column identifiers (`model_ids`):** `c0_d0`, `c0_d1`, `c1_d0`, `c1_d1`
    - **Taxonomy tags:** group `structured_rules` · Capability probe.
    - **Packaged offline reference:** `load_reference_dataset("parity")` (128 fit / 128 test rows, seed `1729`, archive `reference-v1` — see [Reference Provenance](../reference-provenance.md)).
    - **Implementation:** [fusionbench/scenarios/gates.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/gates.py)

