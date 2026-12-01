# High Dimensional Multiclass

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">high_dim_multiclass</span>
  <span class="fb-badge">Pool Selection</span>
  <span class="fb-badge">16 base models · Multiclass (9 classes)</span>
  <span class="fb-badge fb-badge--oracle">Exact Bayes oracle</span>
</div>

<p class="fb-lead" markdown="1">Nine class pool pairing correlated competent models with noise distractors, where dense stacking memorises finite fitting splits.</p>

Models practical medical imaging ensembles (such as 9-class MedMNIST panels) where many base models and many classes create an overparameterised stacking feature space ($M \times C = 144$ inputs, giving multinomial logistic regression over 1,200 free weights). On finite fitting splits of several hundred to a thousand rows, dense logistic, logit, and gradient boosted stackers drive fitting Brier loss nearly to zero while degrading on held-out data. Uniform averaging is dragged down by the eight noise distractors, whereas sparse selection and compact channel symmetric logit rules generalise cleanly.

## Generative Model & Bayes Oracle

Draw $Y \sim \operatorname{Uniform}\{0, \dots, C-1\}$ with $C = 9$ classes and one-hot vector $\mathbf{e}_Y \in \{0, 1\}^C$. For the $n_{\text{good}} = 8$ informative models, draw shared noise $\boldsymbol{\eta} \sim \mathcal{N}(\mathbf{0}, I_C)$ and private noise $\boldsymbol{\varepsilon}_m \sim \mathcal{N}(\mathbf{0}, I_C)$ with equicorrelation $\rho = \text{corr} = 0.75$, form $\mathbf{z}_m = s\,\mathbf{e}_Y + \sqrt{\rho}\,\boldsymbol{\eta} + \sqrt{1-\rho}\,\boldsymbol{\varepsilon}_m$ ($s = \text{separation} = 2.6$), and emit individually calibrated probabilities $\mathbf{p}_m = \operatorname{softmax}(s\,\mathbf{z}_m)$. Each of the $n_{\text{bad}} = 8$ distractor models emits $\mathbf{p}_j = \operatorname{softmax}(\sigma_{\text{noise}}\,\mathbf{u}_j)$ with $\mathbf{u}_j \sim \mathcal{N}(\mathbf{0}, I_C)$ independent of $Y$ and $\sigma_{\text{noise}} = \text{noise\_scale} = 0.8$.

| Model columns | Role in the ensemble pool |
| --- | --- |
| `good_0` … `good_7` | Eight individually calibrated 9-class models sharing equicorrelated logit noise ($\rho = 0.75$). |
| `noise_0` … `noise_7` | Eight uninformative 9-class distractors whose 72 output coordinates inflate dense meta-learner capacity. |

**Bayes-optimal fusion rule**

Discard the uninformative distractors and sum the centered log probabilities $\tilde{\mathbf{z}}_m = \log \mathbf{p}_m - \frac{1}{C}\sum_{c'} \log p_{m,c'}$ of the $n_{\text{good}}$ informative models, rescaled by the equicorrelated precision factor $1 / (1 + (n_{\text{good}} - 1)\rho)$:

$$
q^\star_c(\mathbf{p}) \propto \exp\!\left(\frac{1}{1 + (n_{\text{good}} - 1)\rho} \sum_{m=0}^{n_{\text{good}}-1} \tilde{z}_{m, c}\right).
$$

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/high_dim_multiclass.png" alt="High Dimensional Multiclass diagnostic figure">
  <figcaption markdown="1">**Left:** Each fit size adds examples to the previous fit sample. The solid curves show performance on the same 2,048 held-out rows. The dotted logistic stacking curve shows its fit loss. **Middle:** Held-out Brier loss for the best single model selected on the fitting split, simple averaging, Top-N, Caruana selection, logistic stacking, gradient-boosted stacking, and the Bayes oracle. **Right:** Sweeping `n_bad` shows how each reference baseline tracks or diverges from the Bayes oracle. The middle and right panels use 1,024 rows per split. All panels use seed 1729.</figcaption>
</figure>

| Method | Models used | Test Brier ↓ | Excess over Oracle |
| --- | ---: | ---: | ---: |
| Best single (good_6) | `1 / 16` | `0.2094` | `+0.0703` |
| Simple average | `16 / 16` | `0.3719` | `+0.2328` |
| Top-N (Brier) | `7 / 16` | `0.1582` | `+0.0191` |
| Caruana (Brier) | `8 / 16` | `0.1589` | `+0.0198` |
| Stacking LR | `16 / 16` | `0.1944` | `+0.0552` |
| Stacking GBDT | `16 / 16` | `0.1595` | `+0.0204` |
| Bayes oracle | `16 / 16` | `0.1391` | — |

## Controlled Interventions

Vary `n_bad` from `0` to `16` or run `sample_efficiency_sweep` over `fit_ns=(128, 256, 512, 1024)` to trace how dense multinomial stackers overfit relative to sparse selection and compact channel symmetric rules.

```python
from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.methods.averaging import SimpleAverage, TopN
from fusionbench.methods.stacking import StackingLR

baselines = [SimpleAverage(), TopN(metric="brier"), StackingLR(c_value=1.0)]

default_bank = generate_dataset("high_dim_multiclass", n_per_split=1_024, seed=1729)
variant_bank = generate_dataset("high_dim_multiclass", n_per_split=1_024, seed=1729, n_bad=0)

for label, ds in [("Default", default_bank), ("No noise distractors (n_bad=0)", variant_bank)]:
    res = evaluate_dataset(ds, baselines)
    print(f"=== {label} ===")
    print(res[["method", "fit_brier", "test_brier"]].to_string(index=False))
```

| Parameter | Default | Role | Effect |
| --- | --- | --- | --- |
| `n_bad` | `8` | **Primary** | Number of uninformative noise models concentrated near 0.5. |
| `n_classes` | `9` | **Primary** | Number of target classes (integer ≥ 2; ≥ 3 for the multiclass confusion panels). |
| `corr` | `0.75` | **Primary** | Correlation of Gaussian logit noise within each class. Setting 0.0 removes shared noise. |
| `n_good` | `8` | Secondary | Number of informative base models observing the target label. |
| `separation` | `2.6` | Secondary | Positive Gaussian logit separation added to the true class by each correlated informative model. |
| `noise_scale` | `0.8` | Secondary | Nonnegative standard deviation of random logits emitted by each uninformative multiclass distractor model. |

??? note "API reference & reproducibility details"
    - **Scenario ID:** `high_dim_multiclass`
    - **Default tensor shape:** `(n_per_split, 16, 9)` · primary metric `brier`
    - **Column identifiers (`model_ids`):** `good_0`, `good_1`, `good_2`, `good_3`, `good_4`, `good_5`, `good_6`, `good_7`, …, `noise_7`
    - **Taxonomy tags:** group `pool_selection` · Operational stress.
    - **Packaged offline reference:** `load_reference_dataset("high_dim_multiclass")` (128 fit / 128 test rows, seed `1729`, archive `reference-v8` — see [Reference Provenance](../reference-provenance.md)).
    - **Implementation:** [fusionbench/scenarios/high_dim_multiclass.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/high_dim_multiclass.py)

