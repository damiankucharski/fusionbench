# Cloned Shortcut

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">cloned_shortcut</span>
  <span class="fb-badge">Transfer & Shift</span>
  <span class="fb-badge">8 base models · Binary (2 classes)</span>
  <span class="fb-badge fb-badge--oracle">Exact Bayes oracle</span>
</div>

<p class="fb-lead" markdown="1">Six cloned shortcut models forming a fragile majority against two independent stable models.</p>

Couples amplification by majority voting with shortcut reversal on the test split. Six shortcut models copy a single underlying vote (`clone_probability=1.0`), creating an illusory 6-to-2 consensus during fitting that reverses together on test instances (`test_reversal_probability=1.0`). Even simple averaging is overwhelmed by the six cloned votes, while learned combiners fitted on the training split invert even more severely.

## Generative Model & Bayes Oracle

Draw $Y \sim \operatorname{Bernoulli}(0.5)$, two independent stable votes (`stable_accuracy` $= 0.75$), and six shortcut votes (`shortcut_accuracy` $= 0.80$). With probability `clone_probability`, all six shortcut models copy the first shortcut vote; on test instances, with probability `test_reversal_probability`, all six shortcut votes flip sign simultaneously.

| Model columns | Role in the ensemble pool |
| --- | --- |
| `stable_0`, `stable_1` | Two independent base models invariant to shift ($75\%$ accuracy). |
| `shortcut_0` … `shortcut_5` | Six shortcut models sharing one cloned vote that reverses on the test split. |

**Bayes-optimal fusion rule**

Integrates over the latent cloning event and reversal rate of each split given the observed counts of
positive stable and shortcut votes. As in `environment_shortcut`, the test oracle knows the target reversal
law, whereas an invariant combiner must rely on the two stable models.

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/cloned_shortcut.png" alt="Cloned Shortcut diagnostic figure">
  <figcaption markdown="1">**Left:** Slopegraph of individual Brier loss from fit to test exposes which base models invert under deployment shift. **Middle:** Hollow circles show fit Brier and filled circles show test Brier for each baseline and the split Bayes oracle, exposing reversal between training and test. **Right:** Sweeping `test_reversal_probability` shows how each reference baseline tracks or diverges from the Bayes oracle. Evaluated on 1,024 fit / 1,024 test instances (seed 1729).</figcaption>
</figure>

| Method | Models used | Fit Brier ↓ | Test Brier ↓ | Shift Δ (Test − Fit) |
| --- | ---: | ---: | ---: | ---: |
| Best single (shortcut_0) | `1 / 8` | `0.3062` | `1.0784` | `+0.7723` |
| Simple average | `8 / 8` | `0.2780` | `0.8274` | `+0.5494` |
| Top-N (Brier) | `8 / 8` | `0.2780` | `0.8274` | `+0.5494` |
| Caruana (Brier) | `3 / 8` | `0.2714` | `0.6656` | `+0.3942` |
| Stacking LR | `8 / 8` | `0.1900` | `0.6769` | `+0.4869` |
| Stacking GBDT | `8 / 8` | `0.1898` | `0.6756` | `+0.4858` |
| Bayes oracle | `8 / 8` | `0.1923` | `0.1983` | `+0.0060` |

## Controlled Interventions

Factorially cross `clone_probability` (0 vs. 1) with `test_reversal_probability` (0 vs. 1) to separate the cost of counting cloned votes from the cost of polarity reversal at deployment.

```python
from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.methods.averaging import SimpleAverage, TopN
from fusionbench.methods.stacking import StackingLR

baselines = [SimpleAverage(), TopN(metric="brier"), StackingLR(c_value=1.0)]

default_bank = generate_dataset("cloned_shortcut", n_per_split=1_024, seed=1729)
variant_bank = generate_dataset("cloned_shortcut", n_per_split=1_024, seed=1729, test_reversal_probability=0.0)

for label, ds in [("Default", default_bank), ("No reversal on test (test_reversal_probability=0.0)", variant_bank)]:
    res = evaluate_dataset(ds, baselines)
    print(f"=== {label} ===")
    print(res[["method", "fit_brier", "test_brier"]].to_string(index=False))
```

| Parameter | Default | Role | Effect |
| --- | --- | --- | --- |
| `test_reversal_probability` | `1.0` | **Primary** | Probability in [0, 1] that the shortcut flips polarity on a test instance. |
| `clone_probability` | `1.0` | **Primary** | Probability in [0, 1] that all six shortcut models copy a single shared shortcut vote on a given instance. |

??? note "API reference & reproducibility details"
    - **Scenario ID:** `cloned_shortcut`
    - **Default tensor shape:** `(n_per_split, 8, 2)` · primary metric `brier`
    - **Column identifiers (`model_ids`):** `stable_0`, `stable_1`, `shortcut_0`, `shortcut_1`, `shortcut_2`, `shortcut_3`, `shortcut_4`, `shortcut_5`
    - **Taxonomy tags:** group `transfer_shift` · Operational stress.
    - **Packaged offline reference:** `load_reference_dataset("cloned_shortcut")` (128 fit / 128 test rows, seed `1729`, archive `reference-v4` — see [Reference Provenance](../reference-provenance.md)).
    - **Implementation:** [fusionbench/scenarios/cloned_shortcut.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/cloned_shortcut.py)

