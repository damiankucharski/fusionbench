# Shared Confusion Panel

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">shared_confusion_panel</span>
  <span class="fb-badge">Additional Generator</span>
  <span class="fb-badge">3 base models · Multiclass (10 classes)</span>
  <span class="fb-badge fb-badge--muted">Evaluated on labels</span>
</div>

<p class="fb-lead" markdown="1">Control which wrong class each model favours on examples of a given class.</p>

Extends `multiclass_provider_panel` with exact, controllable matrices for redirecting incorrect predictions. By swapping the largest wrong class probability of each model into a specified destination class without altering its true class probability or sorted score distribution, this generator isolates how much value a multiclass combiner extracts from *which* wrong class each base model prefers.

## Generative Model & Bayes Oracle

Start with [Multiclass Panel & Voting](multiclass_provider_panel.md). With probability `strength`,
each model $j$ selects its own `provider_matrices[j]` with probability `deviation_mix` and
`shared_matrix` otherwise. It samples a destination from the weights in row $Y$ and swaps
that score with its largest wrong-class score, breaking ties at random. Zero rows leave the
scores unchanged. By default `strength=0.0`, so no swaps occur.

| Model columns | Role in the ensemble pool |
| --- | --- |
| `provider_0` … `provider_2` | Three heterogeneous $C$-class base models subject to configurable shared or private wrong class swaps. |

**Bayes-optimal fusion rule**

Evaluate on held-out labels. This generator supports arbitrary destination weights and finite vote
counts, and supplies no general posterior. For a fixed continuous case with an exact oracle, see
[Similar Classes 3 ↔ 8](similar_classes_38.md).

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/shared_confusion_panel.png" alt="Shared Confusion Panel diagnostic figure">
  <figcaption markdown="1">**Left:** At default settings (strength = 0), no wrong class swaps are injected and runner-up frequencies stay roughly uniform until shared_matrix and strength > 0 are supplied. **Right:** Held-out Brier loss for the best single model selected on the fitting split, simple averaging, Top-N, Caruana selection, logistic stacking, and gradient-boosted stacking. Evaluated on 1,024 fit / 1,024 test instances (seed 1729).</figcaption>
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

Compare `strength=0.0` with `strength=1.0` at the same seed and class count with a populated `shared_matrix`. To vary `deviation_mix`, supply different `provider_matrices` too. When omitted, all three models reuse the shared matrix and the setting has no effect.

```python
from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.methods.averaging import SimpleAverage, TopN
from fusionbench.methods.stacking import StackingLR

baselines = [SimpleAverage(), TopN(metric="brier"), StackingLR(c_value=1.0)]

default_bank = generate_dataset("shared_confusion_panel", n_per_split=1_024, seed=1729)
variant_bank = generate_dataset("shared_confusion_panel", n_per_split=1_024, seed=1729, n_classes=3, strength=1.0, shared_matrix=[[0, 1, 0], [1, 0, 0], [0, 0, 0]])

for label, ds in [("Default", default_bank), ("Three-class symmetric 0 ↔ 1 confusion", variant_bank)]:
    res = evaluate_dataset(ds, baselines)
    print(f"=== {label} ===")
    print(res[["method", "fit_brier", "test_brier"]].to_string(index=False))
```

| Parameter | Default | Role | Effect |
| --- | --- | --- | --- |
| `shared_matrix` | `None` | **Primary** | Nonnegative $C \times C$ matrix (zero diagonal) specifying shared preferred wrong class destinations. |
| `strength` | `0.0` | **Primary** | Probability in [0, 1] of redirecting the largest wrong-class score for each instance and model. A row of zero destination weights leaves the scores unchanged. |
| `deviation_mix` | `0.0` | **Primary** | Probability in [0, 1] that a confused prediction uses a destination class specific to that model rather than the shared confusion matrix. |
| `n_classes` | `10` | Secondary | Number of target classes (integer ≥ 2; ≥ 3 for the multiclass confusion panels). |
| `separation` | `6.0` | Secondary | Base logit separation added to the true class before applying difficulty and model strength multipliers. |
| `hard_fraction` | `0.15` | Secondary | Fraction of instances marked as difficult, in [0, 1]. |
| `hard_scale` | `0.55` | Secondary | Multiplier in [0, 1] attenuating class separation on difficult instances. |
| `shared_error` | `0.65` | Secondary | Fraction in [0, 1] of Gaussian logit noise shared across all three base models for each class. |
| `strengths` | `(1.0, 0.9, 0.8)` | Secondary | Three nonnegative signal strength multipliers, one for each base model. |
| `temperatures` | `(1.5, 1.0, 0.75)` | Secondary | Three positive softmax temperature divisors, one for each base model. |
| `votes` | `(31, 7)` | Secondary | Two nonnegative integers specifying finite multinomial vote counts for models 1 and 2 (`0` keeps continuous probabilities). |
| `confusion_bias` | `0.0` | Secondary | Nonnegative logit boost added to a wrong class specific to each model on difficult instances. |
| `provider_matrices` | `None` | Secondary | Three $C \times C$ matrices specifying wrong class destinations private to each model (`None` reuses `shared_matrix`). |

??? note "API reference & reproducibility details"
    - **Scenario ID:** `shared_confusion_panel`
    - **Default tensor shape:** `(n_per_split, 3, 10)` · primary metric `brier`
    - **Column identifiers (`model_ids`):** `provider_0`, `provider_1`, `provider_2`
    - **Taxonomy tags:** Additional configurable generator.
    - **Availability:** Registered generator loaded by explicit ID via `generate_dataset` (not part of the fixed 36-scenario aggregate suite).
    - **Implementation:** [fusionbench/scenarios/shared_confusion_panel.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/shared_confusion_panel.py)

