# Class Specialist Pool

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">class_specialist</span>
  <span class="fb-badge">Context Routing</span>
  <span class="fb-badge">8 base models · Multiclass (6 classes)</span>
  <span class="fb-badge fb-badge--oracle">Exact Bayes oracle</span>
</div>

<p class="fb-lead" markdown="1">Multiclass pool pairing moderate generalists with one dedicated specialist for each class.</p>

Tests whether a fusion method can route evidence by class rather than assigning a single scalar weight to each base model. Two moderate generalists cover all six classes, while six dedicated specialists each recognise one class accurately and output isotropic noise on the remaining five classes. Because every specialist scores poorly on global accuracy and overall Brier loss, ranking methods such as Top-N and Caruana selection discard all six specialists, and uniform averaging dilutes each specialist across the whole pool. Only combiners that weight individual class channels can exploit the specialists alongside the generalists.

## Generative Model & Bayes Oracle

Draw $Y \sim \operatorname{Uniform}\{0, \dots, C-1\}$ with $C = 6$ classes. Draw independent standard normal noise $\varepsilon_{m,c} \sim \mathcal{N}(0, 1)$ for every model $m$ and class $c$, and compute $p_m = \operatorname{softmax}(z_m)$ from

$$
z_{g, c} = s_{\text{gen}}\,\mathbb{1}[c = Y] + \varepsilon_{g, c}, \qquad
z_{\text{spec}_r, c} = s_{\text{spec}}\,\mathbb{1}[Y = r \land c = r] + \varepsilon_{\text{spec}_r, c},
$$

for generalists $g \in \{0, \dots, k_{\text{gen}}-1\}$ with $s_{\text{gen}} = \text{generalist\_strength} = 1.6$ and specialists $r \in \{0, \dots, C-1\}$ with $s_{\text{spec}} = \text{specialist\_strength} = 3.2$.

| Model columns | Role in the ensemble pool |
| --- | --- |
| `generalist_0`, `generalist_1` | Moderate multiclass models informative across all six classes. |
| `specialist_0` … `specialist_5` | Dedicated specialists: `specialist_r` detects class $r$ strongly when $Y = r$ and emits isotropic noise on all other classes. |

**Bayes-optimal fusion rule**

Let $\tilde{z}_{m, c} = \log p_{m, c} - \frac{1}{C}\sum_{c'=0}^{C-1}\log p_{m, c'}$ denote the centered log probability of model $m$ on class $c$. Because the quadratic norm term cancels identically across all $C$ classes, the exact Bayes posterior combines the generalists across every class with each specialist on its dedicated channel:

$$
q^\star_y(\mathbf{p}) \propto \exp\!\left(s_{\text{gen}}\sum_{g=0}^{k_{\text{gen}}-1}\tilde{z}_{g, y} + s_{\text{spec}}\,\tilde{z}_{\text{spec}_y, y}\right).
$$

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/class_specialist.png" alt="Class Specialist Pool diagnostic figure">
  <figcaption markdown="1">**Left:** Two generalists achieve moderate accuracy across all six classes while each specialist excels on one dedicated class and guesses elsewhere. **Middle:** Held-out Brier loss for the best single model selected on the fitting split, simple averaging, Top-N, Caruana selection, logistic stacking, gradient-boosted stacking, and the Bayes oracle. **Right:** Sweeping `specialist_strength` shows how each reference baseline tracks or diverges from the Bayes oracle. Evaluated on 1,024 fit / 1,024 test instances (seed 1729).</figcaption>
</figure>

| Method | Models used | Test Brier ↓ | Excess over Oracle |
| --- | ---: | ---: | ---: |
| Best single (generalist_0) | `1 / 8` | `0.5216` | `+0.4902` |
| Simple average | `8 / 8` | `0.6010` | `+0.5697` |
| Top-N (Brier) | `2 / 8` | `0.4472` | `+0.4159` |
| Caruana (Brier) | `2 / 8` | `0.4487` | `+0.4173` |
| Stacking LR | `8 / 8` | `0.0722` | `+0.0409` |
| Stacking GBDT | `8 / 8` | `0.0537` | `+0.0224` |
| Bayes oracle | `8 / 8` | `0.0314` | — |

## Controlled Interventions

Set `specialist_strength=0.0` to reduce all specialists to pure noise (so global pruning matches the oracle), then increase `specialist_strength` to test channel specific routing against scalar model selection.

```python
from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.methods.averaging import SimpleAverage, TopN
from fusionbench.methods.stacking import StackingLR

baselines = [SimpleAverage(), TopN(metric="brier"), StackingLR(c_value=1.0)]

default_bank = generate_dataset("class_specialist", n_per_split=1_024, seed=1729)
variant_bank = generate_dataset("class_specialist", n_per_split=1_024, seed=1729, specialist_strength=0.0)

for label, ds in [("Default", default_bank), ("Uninformative specialists (specialist_strength=0.0)", variant_bank)]:
    res = evaluate_dataset(ds, baselines)
    print(f"=== {label} ===")
    print(res[["method", "fit_brier", "test_brier"]].to_string(index=False))
```

| Parameter | Default | Role | Effect |
| --- | --- | --- | --- |
| `specialist_strength` | `3.2` | **Primary** | Nonnegative Gaussian logit signal added by each specialist on its dedicated class when that class occurs (0.0 yields uninformative specialists). |
| `generalist_strength` | `1.6` | **Primary** | Nonnegative Gaussian logit separation added to the true class by each generalist model. |
| `n_classes` | `6` | **Primary** | Number of target classes (integer ≥ 2; ≥ 3 for the multiclass confusion panels). |
| `k_generalists` | `2` | Secondary | Number of moderate multiclass generalist models active across all classes (integer ≥ 1). |

??? note "API reference & reproducibility details"
    - **Scenario ID:** `class_specialist`
    - **Default tensor shape:** `(n_per_split, 8, 6)` · primary metric `brier`
    - **Column identifiers (`model_ids`):** `generalist_0`, `generalist_1`, `specialist_0`, `specialist_1`, `specialist_2`, `specialist_3`, `specialist_4`, `specialist_5`
    - **Taxonomy tags:** group `context_routing` · Capability probe, Operational stress.
    - **Packaged offline reference:** `load_reference_dataset("class_specialist")` (128 fit / 128 test rows, seed `1729`, archive `reference-v7` — see [Reference Provenance](../reference-provenance.md)).
    - **Implementation:** [fusionbench/scenarios/class_specialist.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/class_specialist.py)

