# Environment Shortcut

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">environment_shortcut</span>
  <span class="fb-badge">Transfer & Shift</span>
  <span class="fb-badge">2 base models · Binary (2 classes)</span>
  <span class="fb-badge fb-badge--oracle">Exact Bayes oracle</span>
</div>

<p class="fb-lead" markdown="1">A spurious shortcut accurate in training environments that reverses polarity at deployment.</p>

Minimal stress test with two models for shifts in spurious correlations. During fitting, the `shortcut` model appears far superior to the `stable` model (80% aligned environment, giving roughly 82% effective fit accuracy versus 75%). On the test split, the environment mixture flips to 80% reversed, causing any method that relied on the shortcut to suffer severe reversal while the invariant model holds steady.

## Generative Model & Bayes Oracle

In each split, draw $Y \sim \operatorname{Bernoulli}(0.5)$ and latent environment $E \in \{0, 1, 2\}$ according to the mixture vector $\boldsymbol{\pi} = (\pi_0, \pi_1, \pi_2)$, equal to `fit_mix` $= (0.8, 0.1, 0.1)$ on fit and `test_mix` $= (0.1, 0.1, 0.8)$ on test:

* `stable`: matches $Y$ with accuracy $a_S = 0.75$ across all environments, reporting $p_{\text{stable}}(y) \in \{0.25, 0.75\}$.
* `shortcut`: emits binary vote $\hat{y}_H \in \{0, 1\}$ matching $Y$ with accuracy $a_H = 0.90$ ($E = 0$, aligned), $0.50$ ($E = 1$, random), or $1 - a_H = 0.10$ ($E = 2$, reversed), always reporting nominal confidence $\{0.10, 0.90\}$.

| Model columns | Role in the ensemble pool |
| --- | --- |
| `stable` | Invariant base model ($75\%$ accuracy in both fit and test splits). |
| `shortcut` | Environment-dependent model ($90\%$ aligned in training, reversing to $10\%$ at test). |

**Bayes-optimal fusion rule**

Bayes posterior for each split conditioning on its known environment mixture $\boldsymbol{\pi}$, whose marginalised shortcut accuracy is $q_{\text{split}} = \pi_0 a_H + 0.5\pi_1 + \pi_2(1 - a_H)$:

$$
q^\star_{\text{split}}(y \mid \mathbf{p}) \propto p_{\text{stable}}(y)\cdot q_{\text{split}}^{\,\mathbb{1}[\hat{y}_H=y]} (1 - q_{\text{split}})^{\,\mathbb{1}[\hat{y}_H \neq y]}.
$$

Because a fusion method fitted only on the training split cannot observe the future `test_mix`, compare methods against both the split oracle and the invariant `stable` baseline.

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/environment_shortcut.png" alt="Environment Shortcut diagnostic figure">
  <figcaption markdown="1">**Left:** Slopegraph of individual Brier loss from fit to test exposes which base models invert under deployment shift. **Right:** Hollow circles show fit Brier and filled circles show test Brier for each baseline and the split Bayes oracle, exposing reversal between training and test. Evaluated on 1,024 fit / 1,024 test instances (seed 1729).</figcaption>
</figure>

| Method | Models used | Fit Brier ↓ | Test Brier ↓ | Shift Δ (Test − Fit) |
| --- | ---: | ---: | ---: | ---: |
| Best single (shortcut) | `1 / 2` | `0.3716` | `1.2669` | `+0.8953` |
| Simple average | `2 / 2` | `0.2914` | `0.6738` | `+0.3824` |
| Top-N (Brier) | `2 / 2` | `0.2914` | `0.6738` | `+0.3824` |
| Caruana (Brier) | `2 / 2` | `0.2914` | `0.6921` | `+0.4007` |
| Stacking LR | `2 / 2` | `0.2808` | `0.6885` | `+0.4076` |
| Stacking GBDT | `2 / 2` | `0.2797` | `0.6895` | `+0.4098` |
| Bayes oracle | `2 / 2` | `0.2809` | `0.2792` | `-0.0017` |

## Controlled Interventions

First match `test_mix=fit_mix` as a stationary control, then shift mass from the aligned to the reversed environment to map worst-case transfer regret for each method.

```python
from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.methods.averaging import SimpleAverage, TopN
from fusionbench.methods.stacking import StackingLR

baselines = [SimpleAverage(), TopN(metric="brier"), StackingLR(c_value=1.0)]

default_bank = generate_dataset("environment_shortcut", n_per_split=1_024, seed=1729)
variant_bank = generate_dataset("environment_shortcut", n_per_split=1_024, seed=1729, test_mix=[0.8, 0.1, 0.1])

for label, ds in [("Default", default_bank), ("Stationary control (test_mix=fit_mix)", variant_bank)]:
    res = evaluate_dataset(ds, baselines)
    print(f"=== {label} ===")
    print(res[["method", "fit_brier", "test_brier"]].to_string(index=False))
```

| Parameter | Default | Role | Effect |
| --- | --- | --- | --- |
| `test_mix` | `(0.1, 0.1, 0.8)` | **Primary** | Proportions `(aligned, random, reversed)` of the three shortcut environments in the test split (must sum to 1). |
| `fit_mix` | `(0.8, 0.1, 0.1)` | **Primary** | Proportions `(aligned, random, reversed)` of the three shortcut environments in the fitting split (must sum to 1). |
| `stable_only` | `False` | **Primary** | When `True`, replaces shortcut outputs with 0.5 while preserving the column layout. |
| `stable_accuracy` | `0.75` | Secondary | Accuracy of the invariant base model across all environments, in [0.5, 1]. |
| `shortcut_accuracy` | `0.9` | Secondary | Accuracy of the shortcut model in the aligned environment (reversed accuracy equals `1 - shortcut_accuracy`). |

??? note "API reference & reproducibility details"
    - **Scenario ID:** `environment_shortcut`
    - **Default tensor shape:** `(n_per_split, 2, 2)` · primary metric `brier`
    - **Column identifiers (`model_ids`):** `stable`, `shortcut`
    - **Taxonomy tags:** group `transfer_shift` · Operational stress.
    - **Packaged offline reference:** `load_reference_dataset("environment_shortcut")` (128 fit / 128 test rows, seed `1729`, archive `reference-v3` — see [Reference Provenance](../reference-provenance.md)).
    - **Implementation:** [fusionbench/scenarios/environment_shortcut.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/environment_shortcut.py)

