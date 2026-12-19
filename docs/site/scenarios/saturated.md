# Saturated Pool

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">saturated</span>
  <span class="fb-badge">Error Dependence</span>
  <span class="fb-badge">6 base models · Multiclass (4 classes)</span>
  <span class="fb-badge fb-badge--oracle">Exact Bayes oracle</span>
</div>

<p class="fb-lead" markdown="1">Six accurate multiclass models sharing nearly identical logit noise.</p>

Tests parsimony and the principle of doing no harm in a redundant pool of strong models. Six 4-class classifiers each achieve roughly 95% accuracy but share 95% of their Gaussian logit noise (`corr=0.95`), leaving negligible headroom above a single strong model. Complex fusion rules should neither degrade calibration nor pay the inference cost of retaining all six redundant models when one or two suffice.

## Generative Model & Bayes Oracle

Draw $Y \sim \operatorname{Uniform}\{0,\dots,C-1\}$, let $\mathbf{e}_Y \in \{0, 1\}^C$ be the one-hot basis vector for class $Y$, and define the monotone signal strength scale $s = \Phi^{-1}(\min(\text{accuracy}, 0.999))\,(1 + 0.35\ln(\max(C, 2)))$. Here `accuracy` acts as a signal strength parameter (at default $C = 4$ and `accuracy=0.95`, empirical single model accuracy is roughly 89.9%). Draw a shared noise vector $\boldsymbol{\eta} \sim \mathcal{N}(\mathbf{0}, I_C)$ and private noise vectors $\boldsymbol{\varepsilon}_m \sim \mathcal{N}(\mathbf{0}, I_C)$ (where $I_C$ is the $C \times C$ identity matrix), combined with shared variance weight $\rho = \text{corr}$:

$$
\mathbf{z}_m = s\,\mathbf{e}_Y + \sqrt{\rho}\,\boldsymbol{\eta} + \sqrt{1-\rho}\,\boldsymbol{\varepsilon}_m,
\qquad \mathbf{p}_m = \operatorname{softmax}(\mathbf{z}_m).
$$

| Model columns | Role in the ensemble pool |
| --- | --- |
| `m0` … `m5` | Six strong, nearly redundant 4-class models ($95\%$ accuracy, $\rho = 0.95$ shared logit noise). |

**Bayes-optimal fusion rule**

The multiclass Gaussian posterior rescales the pooled centred log probabilities to discount the shared noise variance:

$$
q^\star_c(\mathbf{p}) \propto \exp\!\left(\frac{s}{1 + (K-1)\rho} \sum_{m=1}^{K} \log p_{m,c}\right).
$$

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/saturated.png" alt="Saturated Pool diagnostic figure">
  <figcaption markdown="1">**Left:** Every off-diagonal cell sits near 0.95, showing that all six base models share nearly identical residuals within each class. **Middle:** Held-out Brier loss for the best single model selected on the fitting split, simple averaging, Top-N, Caruana selection, logistic stacking, gradient-boosted stacking, and the Bayes oracle. **Right:** Sweeping `corr` shows how each reference baseline tracks or diverges from the Bayes oracle. Evaluated on 1,024 fit / 1,024 test instances (seed 1729).</figcaption>
</figure>

| Method | Models used | Test Brier ↓ | Excess over Oracle |
| --- | ---: | ---: | ---: |
| Best single (m2) | `1 / 6` | `0.1939` | `+0.0681` |
| Simple average | `6 / 6` | `0.1919` | `+0.0661` |
| Top-N (Brier) | `4 / 6` | `0.1915` | `+0.0656` |
| Caruana (Brier) | `5 / 6` | `0.1914` | `+0.0656` |
| Stacking LR | `6 / 6` | `0.1267` | `+0.0009` |
| Stacking GBDT | `6 / 6` | `0.1324` | `+0.0065` |
| Bayes oracle | `6 / 6` | `0.1258` | — |

## Controlled Interventions

Lower `corr` from `0.95` to `0.20` while keeping marginal accuracy constant to contrast a saturated pool against a genuinely diverse multiclass ensemble.

```python
from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.methods.averaging import SimpleAverage, TopN
from fusionbench.methods.stacking import StackingLR

baselines = [SimpleAverage(), TopN(metric="brier"), StackingLR(c_value=1.0)]

default_bank = generate_dataset("saturated", n_per_split=1_024, seed=1729)
variant_bank = generate_dataset("saturated", n_per_split=1_024, seed=1729, corr=0.2)

for label, ds in [("Default", default_bank), ("Low shared noise (corr=0.2)", variant_bank)]:
    res = evaluate_dataset(ds, baselines)
    print(f"=== {label} ===")
    print(res[["method", "fit_brier", "test_brier"]].to_string(index=False))
```

| Parameter | Default | Role | Effect |
| --- | --- | --- | --- |
| `corr` | `0.95` | **Primary** | Correlation of Gaussian logit noise within each class. Setting 0.0 removes shared noise. |
| `k` | `6` | **Primary** | Number of base models in the pool (positive integer). |
| `n_classes` | `4` | Secondary | Number of target classes (integer ≥ 2; ≥ 3 for the multiclass confusion panels). |
| `accuracy` | `0.95` | Secondary | Controls true-class logit separation; higher values increase individual model accuracy. |

??? note "API reference & reproducibility details"
    - **Scenario ID:** `saturated`
    - **Default tensor shape:** `(n_per_split, 6, 4)` · primary metric `macro_f1`
    - **Column identifiers (`model_ids`):** `m0`, `m1`, `m2`, `m3`, `m4`, `m5`
    - **Taxonomy tags:** group `error_dependence` · Operational stress.
    - **Packaged offline reference:** `load_reference_dataset("saturated")` (128 fit / 128 test rows, seed `1729`, archive `reference-v1` — see [Reference Provenance](../reference-provenance.md)).
    - **Implementation:** [fusionbench/scenarios/committee.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/committee.py)

