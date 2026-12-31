# Shared Confusion Panel

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">shared_confusion_panel</span>
  <span class="fb-badge">Additional Generator</span>
  <span class="fb-badge">3 base models · Multiclass (10 classes)</span>
  <span class="fb-badge fb-badge--oracle">Exact Bayes oracle</span>
</div>

<p class="fb-lead" markdown="1">Change which classes the models confuse while holding each model's Brier loss fixed.</p>

Suppose that when the label is 0, two classifiers both give their largest incorrect score to
class 1. A third tends to favour class 2. A method that knows these tendencies might recover
class 0 from their disagreement. Here you specify the preferred destinations and how often
each classifier follows them. The standard [3 ↔ 8 scenario](similar_classes_38.md) fixes
one such pattern. This generator accepts any number of classes from three upwards.

## Generative Model & Bayes Oracle

Draw a uniform class $y$ and an independent hard-example flag $h$. For each class draw
three Gaussian scores of unit variance with pairwise correlation `shared_error`.
Add `separation` times each model's strength to its score for $y$, multiplying that boost
by `hard_scale` on hard examples. On those examples model $j$ can also boost class
$(y+1+(j\bmod(C-1)))\bmod C$ by `confusion_bias`. Divide by the model's temperature and
apply softmax. These are continuous probabilities.

With probability `strength` each model independently chooses a destination. It uses its own
matrix with probability `deviation_mix` and the shared matrix otherwise. A nonempty row $y$
gives the relative weights of the wrong classes. Swap the selected score with the largest
incorrect score. An empty row leaves the report unchanged. This permutation preserves the
true-class probability and the sum of squared probabilities, hence also the Brier loss.
The extra boost from `confusion_bias` occurs **before** the swap and can change that loss.

| Model columns | Role in the ensemble pool |
| --- | --- |
| `provider_0` … `provider_2` | Three continuous classifiers with strengths, temperatures and optional destination preferences of their own. |

**Bayes-optimal fusion rule**

Consider a candidate label $y$. For model $j$ let $d$ be the observed largest wrong class.
A swap could have moved that score from any of the $C-1$ wrong classes $k$.
Let $a_j$ be the probability of taking no action, including empty rows, and let $b_j(d)$
be the unconditional probability of targeting $d$. Undo the swap between $k$ and $d$ and
weight that possibility by $b_j(d)+a_j\mathbf{1}[k=d]$.

For each triple of possible origins, multiply the three weights by the joint Gaussian
density of the reconstructed, centered temperature-scaled log probabilities.
The change of variables contributes the same factor for every permutation. Sum over
triples and both difficulties with their prior probabilities, then normalize across labels.
Ties have probability zero under this continuous law. Dense matrices can require up to
$(C-1)^3$ triples per candidate label and observation.

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/shared_confusion_panel.png" alt="Shared Confusion Panel diagnostic figure">
  <figcaption markdown="1">**Left:** In the three-class example below, count how often class 1 scores higher than class 2 on class 0 rows. The right panel uses the ten-class default without swaps. **Right:** Held-out Brier loss for the best single model selected on the fitting split, simple averaging, Top-N, Caruana selection, logistic stacking, gradient-boosted stacking, and the Bayes oracle. Evaluated on 1,024 fit / 1,024 test instances (seed 1729).</figcaption>
</figure>

| Method | Models used | Test Brier ↓ | Excess over Oracle |
| --- | ---: | ---: | ---: |
| Best single (provider_2) | `1 / 3` | `0.0638` | `+0.0536` |
| Simple average | `3 / 3` | `0.0663` | `+0.0561` |
| Top-N (Brier) | `2 / 3` | `0.0574` | `+0.0472` |
| Caruana (Brier) | `2 / 3` | `0.0576` | `+0.0474` |
| Stacking LR | `3 / 3` | `0.0201` | `+0.0098` |
| Stacking GBDT | `3 / 3` | `0.0213` | `+0.0111` |
| Bayes oracle | `3 / 3` | `0.0103` | — |

## Controlled Interventions

The default has no swaps. The example uses three classes in both runs. It directs
$0\to1$ and $1\to0$ and leaves reports for class 2 alone. To vary `deviation_mix`, supply
different `provider_matrices`. Otherwise the models reuse the shared preferences.

```python
from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.methods.averaging import SimpleAverage, TopN
from fusionbench.methods.stacking import StackingLR

baselines = [SimpleAverage(), TopN(metric="brier"), StackingLR(c_value=1.0)]

default_bank = generate_dataset("shared_confusion_panel", n_per_split=1_024, seed=1729, n_classes=3)
variant_bank = generate_dataset("shared_confusion_panel", n_per_split=1_024, seed=1729, n_classes=3, strength=1.0, shared_matrix=[[0, 1, 0], [1, 0, 0], [0, 0, 0]])

for label, ds in [("Control", default_bank), ("Three-class symmetric 0 ↔ 1 confusion", variant_bank)]:
    res = evaluate_dataset(ds, baselines)
    print(f"=== {label} ===")
    print(res[["method", "fit_brier", "test_brier"]].to_string(index=False))
```

| Parameter | Default | Role | Effect |
| --- | --- | --- | --- |
| `shared_matrix` | `None` | **Primary** | Nonnegative $C \times C$ matrix (zero diagonal) specifying shared preferred wrong class destinations. |
| `strength` | `0.0` | **Primary** | Probability in [0, 1] of redirecting the largest wrong-class score for each instance and model. A row of zero destination weights leaves the scores unchanged. |
| `deviation_mix` | `0.0` | **Primary** | Probability in [0, 1] that a confused prediction uses a destination class specific to that model rather than the shared confusion matrix. |
| `n_classes` | `10` | Secondary | Number of target classes (integer ≥ 3). |
| `separation` | `6.0` | Secondary | Base logit separation added to the true class before applying difficulty and model strength multipliers. |
| `hard_fraction` | `0.15` | Secondary | Fraction of instances marked as difficult, in [0, 1]. |
| `hard_scale` | `0.55` | Secondary | Multiplier in [0, 1] attenuating class separation on difficult instances. |
| `strengths` | `(1.0, 0.9, 0.8)` | Secondary | Three nonnegative signal strength multipliers, one for each base model. |
| `temperatures` | `(1.5, 1.0, 0.75)` | Secondary | Three positive softmax temperature divisors, one for each base model. |
| `confusion_bias` | `0.0` | Secondary | Nonnegative logit boost added to a wrong class specific to each model on difficult instances. |
| `shared_error` | `0.65` | Secondary | Pairwise logit noise correlation in [0, 1). Perfect correlation would make the density singular. |
| `provider_matrices` | `None` | Secondary | Three $C \times C$ matrices specifying wrong class destinations private to each model (`None` reuses `shared_matrix`). |

??? note "API reference & reproducibility details"
    - **Scenario ID:** `shared_confusion_panel`
    - **Default tensor shape:** `(n_per_split, 3, 10)` · primary metric `brier`
    - **Column identifiers (`model_ids`):** `provider_0`, `provider_1`, `provider_2`
    - **Taxonomy tags:** Additional configurable generator.
    - **Availability:** Registered generator loaded by explicit ID via `generate_dataset` (not part of the fixed 36-scenario aggregate suite).
    - **Implementation:** [fusionbench/scenarios/shared_confusion_panel.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/shared_confusion_panel.py)

