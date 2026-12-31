# Similar Classes 3 ↔ 8

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">similar_classes_38</span>
  <span class="fb-badge">Error Dependence</span>
  <span class="fb-badge">3 base models · Multiclass (10 classes)</span>
  <span class="fb-badge fb-badge--oracle">Exact Bayes oracle</span>
</div>

<p class="fb-lead" markdown="1">Can the identity of a model's strongest wrong prediction help recover the true class?</p>

Imagine three classifiers that often confuse a 3 with an 8. When the label is 3, each classifier puts its largest wrong-class score on 8. This can be its highest score overall. The reverse happens for an 8. Changing which class gets that score preserves each classifier's Brier loss on every example. It can still change what the three predictions tell us together.

## Generative Model & Bayes Oracle

Draw a label uniformly from 0 to 9. Each model starts with Gaussian logit noise of unit variance.
For a given class, the noise has correlation 0.65 across models. Different classes have independent noise.
Add $6s_j$ to the true-class logit of model $j$, reducing this boost to $0.55 \times 6s_j$ on the
15% of examples drawn as hard. All three models see the same difficulty. Each divides its logits by
$T_j$ and applies softmax. All three report continuous probabilities.

For labels 3 and 8, swap the largest wrong-class probability with the score at a chosen destination.
Model $j$ independently chooses the other member of the pair with probability $1-d$ and class $j$
with probability $d$ (`deviation_mix`). If the largest wrong score is already there, nothing moves.
The other eight labels undergo no swaps.

| Model columns | Role in the ensemble pool |
| --- | --- |
| `provider_0` | Strength $s_0=1.0$, temperature $T_0=1.5$, private destination 0. |
| `provider_1` | Strength $s_1=0.9$, temperature $T_1=1.0$, private destination 1. |
| `provider_2` | Strength $s_2=0.8$, temperature $T_2=0.75$, private destination 2. |

**Bayes-optimal fusion rule**

Consider 3 as a possible label. At $d=0$ every model must put its largest score outside class 3
on class 8. If one fails this check, the likelihood of 3 is zero. Otherwise the winning wrong score
could have come from any of nine positions, including 8 itself. The oracle considers every such
combination across the three models. For general $d$, it weights the compatible destinations for
each model by $1-d$ or $d$.

For each possible original report $p_j$, the oracle reconstructs centred logits
$z_{jc}=T_j(\log p_{jc}-\frac{1}{10}\sum_k \log p_{jk})$. It evaluates their **joint** Gaussian
density on the centred subspace, accounting for shared noise. It sums over possible swaps and
both difficulty levels, then normalises the ten label likelihoods under the uniform prior.
To set your own pairs or redirect only a fraction of reports, use the
[Shared Confusion Panel](shared_confusion_panel.md). It uses the same likelihood calculation.

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/similar_classes_38.png" alt="Similar Classes 3 ↔ 8 diagnostic figure">
  <figcaption markdown="1">**Left:** For true class 3 the largest wrong score always goes to class 8, and conversely. For the other eight classes no swap is applied. **Middle:** Held-out Brier loss for the best single model selected on the fitting split, simple averaging, Top-N, Caruana selection, logistic stacking, gradient-boosted stacking, and the Bayes oracle. **Right:** Sweeping `deviation_mix` shows how each reference baseline tracks or diverges from the Bayes oracle. Evaluated on 1,024 fit / 1,024 test instances (seed 1729).</figcaption>
</figure>

| Method | Models used | Test Brier ↓ | Excess over Oracle |
| --- | ---: | ---: | ---: |
| Best single (provider_2) | `1 / 3` | `0.0638` | `+0.0563` |
| Simple average | `3 / 3` | `0.0664` | `+0.0588` |
| Top-N (Brier) | `2 / 3` | `0.0575` | `+0.0499` |
| Caruana (Brier) | `2 / 3` | `0.0577` | `+0.0501` |
| Stacking LR | `3 / 3` | `0.0174` | `+0.0099` |
| Stacking GBDT | `3 / 3` | `0.0196` | `+0.0120` |
| Bayes oracle | `3 / 3` | `0.0076` | — |

## Controlled Interventions

Compare `deviation_mix=0.0` with `deviation_mix=1.0` on the same examples. Check that individual Brier losses stay fixed. Compare the mean, stacking and the oracle on all labels and on the 3 and 8 subset. A method that improves on this subset may also make more mistakes on other labels.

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
    - **Packaged offline reference:** `load_reference_dataset("similar_classes_38")` (128 fit / 128 test rows, seed `1729`, archive `reference-v8` — see [Reference Provenance](../reference-provenance.md)).
    - **Implementation:** [fusionbench/scenarios/shared_confusion_panel.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/shared_confusion_panel.py)

