# Multiclass Committee

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">multiclass_committee</span>
  <span class="fb-badge">Evidence & Calibration</span>
  <span class="fb-badge">8 base models · Multiclass (5 classes)</span>
  <span class="fb-badge fb-badge--oracle">Exact Bayes oracle</span>
</div>

<p class="fb-lead" markdown="1">Independent multiclass classifiers combining evidence across $C$ symmetric classes.</p>

Extends the stationary independent baseline to $C$ classes. Base models receive independent Gaussian logit perturbations around a boost on the true class. Because averaging probability vectors dampens sharp consensus across multiple models, multiplicative aggregation in log space achieves substantially lower Brier loss and sharper calibration than simple averaging.

## Generative Model & Bayes Oracle

Draw $Y \sim \operatorname{Uniform}\{0,\dots,C-1\}$ and define the monotone signal strength scale $s = \Phi^{-1}(\min(\text{accuracy}, 0.999))\,(1 + 0.35\ln(\max(C, 2)))$, where $\Phi^{-1}$ is the inverse standard normal CDF. Here `accuracy` acts as a signal strength parameter rather than exact multiclass top 1 accuracy (at default $C = 5$ and `accuracy=0.60`, empirical single model accuracy is roughly 30.5%). For each model $m \in \{1,\dots,K\}$ and class $c \in \{0,\dots,C-1\}$, form noisy logits using the indicator $\mathbb{1}[c = Y]$ and apply softmax:

$$
z_{m,c} = s\,\mathbb{1}[c = Y] + \varepsilon_{m,c}, \quad \varepsilon_{m,c} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, 1),
\qquad p_{m,c} = \frac{e^{z_{m,c}}}{\sum_{c'=0}^{C-1} e^{z_{m,c'}}}.
$$

| Model columns | Role in the ensemble pool |
| --- | --- |
| `m0` … `m7` | Conditionally independent, symmetric $C$-class classifiers ($K = 8$, $C = 5$ by default). |

**Bayes-optimal fusion rule**

The Gaussian class posterior combines centred log probabilities proportionally to signal strength $s$:

$$
q^\star_c(\mathbf{p}) \propto \exp\!\left(s \sum_{m=1}^{K} \log p_{m,c}\right).
$$

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/multiclass_committee.png" alt="Multiclass Committee diagnostic figure">
  <figcaption markdown="1">**Left:** Multiplicative log-probability fusion concentrates far more probability mass on the true class than linear averaging. **Middle:** Held-out Brier loss for the best single model selected on the fitting split, simple averaging, Top-N, Caruana selection, logistic stacking, gradient-boosted stacking, and the Bayes oracle. **Right:** Nested paired pools over `k` keep labels and shared provider columns fixed across every prefix size, isolating pool scaling relative to the Bayes oracle. Evaluated on 1,024 fit / 1,024 test instances (seed 1729).</figcaption>
</figure>

| Method | Models used | Test Brier ↓ | Excess over Oracle |
| --- | ---: | ---: | ---: |
| Best single (m5) | `1 / 8` | `0.8048` | `+0.2091` |
| Simple average | `8 / 8` | `0.7060` | `+0.1102` |
| Top-N (Brier) | `8 / 8` | `0.7060` | `+0.1102` |
| Caruana (Brier) | `8 / 8` | `0.7056` | `+0.1098` |
| Stacking LR | `8 / 8` | `0.6446` | `+0.0488` |
| Stacking GBDT | `8 / 8` | `0.6617` | `+0.0660` |
| Bayes oracle | `8 / 8` | `0.5957` | — |

## Controlled Interventions

Vary `k` or `n_classes` to verify multiclass scaling before moving to correlated or confused multiclass pools such as `saturated` and `similar_classes_38`.

```python
from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.methods.averaging import SimpleAverage, TopN
from fusionbench.methods.stacking import StackingLR

baselines = [SimpleAverage(), TopN(metric="brier"), StackingLR(c_value=1.0)]

default_bank = generate_dataset("multiclass_committee", n_per_split=1_024, seed=1729)
variant_bank = generate_dataset("multiclass_committee", n_per_split=1_024, seed=1729, k=2)

for label, ds in [("Default", default_bank), ("Two models (k=2)", variant_bank)]:
    res = evaluate_dataset(ds, baselines)
    print(f"=== {label} ===")
    print(res[["method", "fit_brier", "test_brier"]].to_string(index=False))
```

| Parameter | Default | Role | Effect |
| --- | --- | --- | --- |
| `k` | `8` | **Primary** | Number of base models in the pool (positive integer). |
| `n_classes` | `5` | **Primary** | Number of target classes (integer ≥ 2; ≥ 3 for the multiclass confusion panels). |
| `accuracy` | `0.6` | **Primary** | Controls true-class logit separation; higher values increase individual model accuracy. |

??? note "API reference & reproducibility details"
    - **Scenario ID:** `multiclass_committee`
    - **Default tensor shape:** `(n_per_split, 8, 5)` · primary metric `macro_f1`
    - **Column identifiers (`model_ids`):** `m0`, `m1`, `m2`, `m3`, `m4`, `m5`, `m6`, `m7`
    - **Taxonomy tags:** group `evidence_calibration` · Capability probe, Reference control.
    - **Packaged offline reference:** `load_reference_dataset("multiclass_committee")` (128 fit / 128 test rows, seed `1729`, archive `reference-v1` — see [Reference Provenance](../reference-provenance.md)).
    - **Implementation:** [fusionbench/scenarios/calibration.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/calibration.py)

