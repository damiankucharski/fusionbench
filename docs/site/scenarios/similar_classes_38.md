# Similar Classes 3 ↔ 8

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">similar_classes_38</span>
  <span class="fb-badge">Error Dependence</span>
  <span class="fb-badge">3 base models · Multiclass (10 classes)</span>
  <span class="fb-badge fb-badge--muted">Evaluated on labels</span>
</div>

<p class="fb-lead" markdown="1">Ten-class pool with a targeted confusion between classes 3 and 8.</p>

Probes whether a multiclass fusion method can exploit off-diagonal confusion structure rather than combining each class channel independently. Three heterogeneous base models classify ten synthetic classes; on affected instances of class 3 (or 8), each model swaps its largest incorrect class probability into class 8 (or 3), preserving the probability assigned to the true class while creating a signature across classes that full multinomial stacking can learn.

## Generative Model & Bayes Oracle

Built atop `shared_confusion_panel` with $C = 10$ classes, three heterogeneous base models (continuous, 31 votes, and 7 votes), `strength=1.0`, and symmetric confusion target $3 \leftrightarrow 8$. For each instance with $Y \in \{3, 8\}$, each model swaps its largest incorrect class probability into the paired class (with probability $1 - \text{deviation\_mix}$) or into a destination class $j$ private to model $j \in \{0, 1, 2\}$ (with probability `deviation_mix`), leaving $p_{j,Y}$ and the sorted probability multiset unchanged.

| Model columns | Role in the ensemble pool |
| --- | --- |
| `provider_0` | Strongest continuous 10-class model (strength $1.0$, temperature $1.5$). |
| `provider_1` | Intermediate discrete model reporting proportions over $31$ votes (strength $0.9$). |
| `provider_2` | Coarse discrete model reporting proportions over $7$ votes (strength $0.8$). |

**Bayes-optimal fusion rule**

No closed-form Bayes posterior conditioned on the predicted probabilities is exposed in `Dataset` because
latent instance difficulty, shared Gaussian logit noise, and multinomial vote quantisation interact jointly.
Evaluate against held-out test labels overall and restricted to classes 3 and 8.

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/similar_classes_38.png" alt="Similar Classes 3 ↔ 8 diagnostic figure">
  <figcaption markdown="1">**Left:** Runner-up wrong class frequencies concentrate sharply on the swapped pair (3 → 8 and 8 → 3), while all other off-diagonal cells stay near uniform. **Middle:** Held-out Brier loss for the best single model selected on the fitting split, simple averaging, Top-N, Caruana selection, logistic stacking, and gradient-boosted stacking. **Right:** Sweeping `deviation_mix` shows how the reference baselines respond across controlled parameter values. Evaluated on 1,024 fit / 1,024 test instances (seed 1729).</figcaption>
</figure>

| Method | Models used | Fit Brier ↓ | Test Brier ↓ |
| --- | ---: | ---: | ---: |
| Best single (provider_1) | `1 / 3` | `0.0685` | `0.0678` |
| Simple average | `3 / 3` | `0.0682` | `0.0710` |
| Top-N (Brier) | `2 / 3` | `0.0628` | `0.0670` |
| Caruana (Brier) | `2 / 3` | `0.0619` | `0.0645` |
| Stacking LR | `3 / 3` | `0.0064` | `0.0185` |
| Stacking GBDT | `3 / 3` | `0.0004` | `0.0189` |

## Controlled Interventions

Compare `deviation_mix=0.0` (all three models share the 3 ↔ 8 confusion) with `deviation_mix=1.0` (private wrong destinations for each model) and inspect Brier loss on classes 3 and 8, where gains from cross-class stacking concentrate.

```python
from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.methods.averaging import SimpleAverage, TopN
from fusionbench.methods.stacking import StackingLR

baselines = [SimpleAverage(), TopN(metric="brier"), StackingLR(c_value=1.0)]

default_bank = generate_dataset("similar_classes_38", n_per_split=1_024, seed=1729)
variant_bank = generate_dataset("similar_classes_38", n_per_split=1_024, seed=1729, deviation_mix=1.0)

for label, ds in [("Default", default_bank), ("Private confusions per model (deviation_mix=1.0)", variant_bank)]:
    res = evaluate_dataset(ds, baselines)
    print(f"=== {label} ===")
    print(res[["method", "fit_brier", "test_brier"]].to_string(index=False))
```

| Parameter | Default | Role | Effect |
| --- | --- | --- | --- |
| `deviation_mix` | `0.0` | **Primary** | Probability in [0, 1] that a confused prediction uses a destination class specific to that model rather than the shared confusion matrix. |

??? note "API reference & reproducibility details"
    - **Scenario ID:** `similar_classes_38`
    - **Default tensor shape:** `(n_per_split, 3, 10)` · primary metric `brier`
    - **Column identifiers (`model_ids`):** `provider_0`, `provider_1`, `provider_2`
    - **Taxonomy tags:** group `error_dependence` · Operational stress.
    - **Packaged offline reference:** `load_reference_dataset("similar_classes_38")` (128 fit / 128 test rows, seed `1729`, archive `reference-v2` — see [Reference Provenance](../reference-provenance.md)).
    - **Implementation:** [fusionbench/scenarios/shared_confusion_panel.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/shared_confusion_panel.py)

