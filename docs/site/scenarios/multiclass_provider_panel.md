# Multiclass Panel & Voting

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">multiclass_provider_panel</span>
  <span class="fb-badge">Additional Generator</span>
  <span class="fb-badge">3 base models · Multiclass (10 classes)</span>
  <span class="fb-badge fb-badge--muted">Evaluated on labels</span>
</div>

<p class="fb-lead" markdown="1">Three heterogeneous multiclass models mixing continuous probabilities with quantised vote counts.</p>

Simulates realistic multiclass ensembles combining diverse model families (such as a calibrated neural network or logistic model alongside tree ensembles reporting discrete vote fractions like $k/31$ or $k/7$). Models differ simultaneously in strength, softmax temperature, shared error, difficulty attenuation, and reporting resolution, enabling controlled study of quantisation and temperature mismatch.

## Generative Model & Bayes Oracle

Draw $Y \sim \operatorname{Uniform}\{0,\dots,C-1\}$ ($C = 10$) and difficulty indicator $H \sim \operatorname{Bernoulli}(\text{hard\_fraction})$ (`hard_fraction` $= 0.15$). Each model $j \in \{0, 1, 2\}$ receives shared and private unit-variance Gaussian logits $\mathbf{z}_j$ for each class with pairwise correlation `shared_error` $= 0.65$, a true class boost $\text{separation} \cdot s_j \cdot (\text{hard\_scale} \text{ if } H = 1)$ using strength $s_j$ from `strengths`, optional `confusion_bias` on hard instances, and temperature scaling $\mathbf{p}_j = \operatorname{softmax}(\mathbf{z}_j / T_j)$ using $T_j$ from `temperatures`. Models 1 and 2 then draw multinomial vote frequencies of size `votes` $= (31, 7)$.

| Model columns | Role in the ensemble pool |
| --- | --- |
| `provider_0` | Strongest continuous model (strength $1.0$, temperature $1.5$, unquantised probabilities). |
| `provider_1` | Intermediate discrete model (strength $0.9$, temperature $1.0$, $31$ votes). |
| `provider_2` | Coarser sharp-temperature model (strength $0.8$, temperature $0.75$, $7$ votes). |

**Bayes-optimal fusion rule**

No analytic posterior is exposed in `Dataset` due to the joint interaction of latent difficulty, shared
Gaussian noise, and multinomial vote sampling. Compare methods on held-out test labels.

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/multiclass_provider_panel.png" alt="Multiclass Panel & Voting diagnostic figure">
  <figcaption markdown="1">**Left:** Finite multinomial voting discretises reported probabilities and introduces exact zero class scores. **Middle:** Held-out Brier loss for the best single model selected on the fitting split, simple averaging, Top-N, Caruana selection, logistic stacking, and gradient-boosted stacking. **Right:** Sweeping `shared_error` shows how the reference baselines respond across controlled parameter values. Evaluated on 1,024 fit / 1,024 test instances (seed 1729).</figcaption>
</figure>

| Method | Models used | Fit Brier ↓ | Test Brier ↓ |
| --- | ---: | ---: | ---: |
| Best single (provider_1) | `1 / 3` | `0.0685` | `0.0678` |
| Simple average | `3 / 3` | `0.0679` | `0.0707` |
| Top-N (Brier) | `2 / 3` | `0.0625` | `0.0667` |
| Caruana (Brier) | `2 / 3` | `0.0616` | `0.0643` |
| Stacking LR | `3 / 3` | `0.0069` | `0.0213` |
| Stacking GBDT | `3 / 3` | `0.0004` | `0.0204` |

## Controlled Interventions

Toggle `votes=(0, 0)` vs. `votes=(31, 7)` at the same seed: latent examples stay paired, isolating the exact effect of finite vote quantisation (including exact zero probabilities) on log space vs. probability space fusion methods.

```python
from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.methods.averaging import SimpleAverage, TopN
from fusionbench.methods.stacking import StackingLR

baselines = [SimpleAverage(), TopN(metric="brier"), StackingLR(c_value=1.0)]

default_bank = generate_dataset("multiclass_provider_panel", n_per_split=1_024, seed=1729)
variant_bank = generate_dataset("multiclass_provider_panel", n_per_split=1_024, seed=1729, votes=[0, 0])

for label, ds in [("Default", default_bank), ("Continuous probabilities (votes=(0, 0))", variant_bank)]:
    res = evaluate_dataset(ds, baselines)
    print(f"=== {label} ===")
    print(res[["method", "fit_brier", "test_brier"]].to_string(index=False))
```

| Parameter | Default | Role | Effect |
| --- | --- | --- | --- |
| `votes` | `(31, 7)` | **Primary** | Two nonnegative integers specifying finite multinomial vote counts for models 1 and 2 (`0` keeps continuous probabilities). |
| `shared_error` | `0.65` | **Primary** | Fraction in [0, 1] of Gaussian logit noise shared across all three base models for each class. |
| `confusion_bias` | `0.0` | **Primary** | Nonnegative logit boost added to a wrong class specific to each model on difficult instances. |
| `n_classes` | `10` | Secondary | Number of target classes (integer ≥ 2; ≥ 3 for the multiclass confusion panels). |
| `separation` | `6.0` | Secondary | Base logit separation added to the true class before applying difficulty and model strength multipliers. |
| `hard_fraction` | `0.15` | Secondary | Fraction of instances marked as difficult, in [0, 1]. |
| `hard_scale` | `0.55` | Secondary | Multiplier in [0, 1] attenuating class separation on difficult instances. |
| `strengths` | `(1.0, 0.9, 0.8)` | Secondary | Three nonnegative signal strength multipliers, one for each base model. |
| `temperatures` | `(1.5, 1.0, 0.75)` | Secondary | Three positive softmax temperature divisors, one for each base model. |

??? note "API reference & reproducibility details"
    - **Scenario ID:** `multiclass_provider_panel`
    - **Default tensor shape:** `(n_per_split, 3, 10)` · primary metric `brier`
    - **Column identifiers (`model_ids`):** `provider_0`, `provider_1`, `provider_2`
    - **Taxonomy tags:** Additional configurable generator.
    - **Availability:** Registered generator loaded by explicit ID via `generate_dataset` (not part of the fixed 36-scenario aggregate suite).
    - **Implementation:** [fusionbench/scenarios/multiclass_provider_panel.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/multiclass_provider_panel.py)

