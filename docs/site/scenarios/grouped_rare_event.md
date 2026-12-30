# Grouped Rare Event

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">grouped_rare_event</span>
  <span class="fb-badge">Grouped Sampling</span>
  <span class="fb-badge">8 base models · Binary (2 classes)</span>
  <span class="fb-badge fb-badge--oracle">Bayes oracle by quadrature</span>
</div>

<p class="fb-lead" markdown="1">How much can a fusion method learn from 128 examples drawn from just 16 scenes?</p>

Think of a row as one pixel and a scene as an image. Nearby pixels may share a signal, and a model can make a similar error across an entire image. At `scene_size=8`, the 128 fitting rows in the reference bank come from 16 independent scenes. A model that happens to work well on a few of those scenes may get too much weight when predicting on new images.

## Generative Model & Bayes Oracle

Group instances into scenes $g(i) = \lfloor i / L \rfloor$ of length $L = \text{scene_size}$. Draw independent standard normal scene and row signals $u_g, v_i \sim \mathcal{N}(0, 1)$ to form the latent logit $\xi_i$ and binary label $Y_i$:

$$
\xi_i = 0.9\, u_{g(i)} + 0.8\, v_i - \text{event_offset}, \qquad
Y_i \sim \operatorname{Bernoulli}\!\bigl(\sigma(1.8\,\xi_i)\bigr).
$$

Each model starts with logit $1.3\,\xi_i + \sqrt{1.4725}\,d_m e_{i,m}$. The noise scales
$d_m$ increase across the eight models with root mean square one. The Gaussian residuals $e_{i,m}$
have variance one. By default, 85% of each residual's variance comes from a component that persists
across rows of the same scene. A separate setting controls how much noise the models share with
one another (35% by default).

Each scene independently activates a specialist with probability 0.20. On these scenes model 3
replaces its logit with a weighted average of its original logit (25%) and the true logit
$1.8\,\xi_i$ (75%). All models apply the sigmoid to their final logits.

| Model columns | Role in the ensemble pool |
| --- | --- |
| `provider_0` … `provider_7` | Eight classifiers with different noise levels. In the default column order, `provider_3` is the specialist. |

**Bayes-optimal fusion rule**

The oracle sees the eight predictions $\mathbf p$ for **one row**. It first infers how likely it is
that the specialist is active ($A=1$). For each possible state, conditioning on the reported logits
gives a Gaussian distribution for the unknown signal $\xi$. The oracle averages the event probability
over this distribution using Gauss–Hermite quadrature, then combines the two answers:

$$
\Pr(Y=1 \mid \mathbf p) =
\sum_{a=0}^1 \Pr(A=a \mid \mathbf p)\,
\mathbb{E}[\sigma(1.8\,\xi) \mid \mathbf p,A=a].
$$

The `posterior` field returned by `sample()` is the event probability at the **actual** hidden
signal. It is a generator diagnostic. Neither the fusion method nor the oracle gets that value,
the activation flag, or other rows from the same scene as input to this calculation.

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/grouped_rare_event.png" alt="Grouped Rare Event diagnostic figure">
  <figcaption markdown="1">**Left:** Shaded bands mark whole scenes where the hidden specialist activates; errors fluctuate sharply across scenes rather than rows. **Middle:** Held-out Brier loss for the best single model selected on the fitting split, simple averaging, Top-N, Caruana selection, logistic stacking, gradient-boosted stacking, and the Bayes oracle. **Right:** Sweeping `scene_error_share` shows how each reference baseline tracks or diverges from the Bayes oracle. Evaluated on 1,024 fit / 1,024 test instances (seed 1729).</figcaption>
</figure>

| Method | Models used | Test Brier ↓ | Excess over Oracle |
| --- | ---: | ---: | ---: |
| Best single (provider_0) | `1 / 8` | `0.1469` | `+0.0145` |
| Simple average | `8 / 8` | `0.1539` | `+0.0216` |
| Top-N (Brier) | `2 / 8` | `0.1404` | `+0.0080` |
| Caruana (Brier) | `2 / 8` | `0.1405` | `+0.0082` |
| Stacking LR | `8 / 8` | `0.1382` | `+0.0059` |
| Stacking GBDT | `8 / 8` | `0.1345` | `+0.0022` |
| Bayes oracle | `8 / 8` | `0.1323` | — |

## Controlled Interventions

Split or bootstrap by `scene_id`. Increase `scene_size` at a fixed row budget and measure how much the selected models vary across draws. This changes how many independent scenes are available, while leaving the distribution of a single row unchanged.

```python
from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.methods.averaging import SimpleAverage, TopN
from fusionbench.methods.stacking import StackingLR

baselines = [SimpleAverage(), TopN(metric="brier"), StackingLR(c_value=1.0)]

default_bank = generate_dataset("grouped_rare_event", n_per_split=1_024, seed=1729)
variant_bank = generate_dataset("grouped_rare_event", n_per_split=1_024, seed=1729, scene_size=16)

for label, ds in [("Default", default_bank), ("Fewer independent scenes (scene_size=16)", variant_bank)]:
    res = evaluate_dataset(ds, baselines)
    print(f"=== {label} ===")
    print(res[["method", "fit_brier", "test_brier"]].to_string(index=False))
```

| Parameter | Default | Role | Effect |
| --- | --- | --- | --- |
| `scene_size` | `8` | **Primary** | Number of correlated instances drawn per independent scene (positive integer). |
| `scene_error_share` | `0.85` | **Primary** | Fraction in [0, 1] of residual variance persisted across all instances belonging to the same scene. |
| `common_error_share` | `0.35` | **Primary** | Fraction in [0, 1] of residual variance shared across models in the correlated bloc. |
| `specialist_rate` | `0.2` | **Primary** | Probability in [0, 1] that an entire scene activates the specialist. |
| `event_offset` | `2.0` | Secondary | Constant subtracted from the latent logit signal; larger values reduce positive prevalence. |
| `heterogeneity` | `0.5` | Secondary | Spread in [0, 1] of residual noise scales across the eight base models (0.0 gives equal scales). |
| `specialist_strength` | `0.75` | Secondary | Interpolation weight in [0, 1] pulling the logit of the specialist toward the true latent logit on active scenes. |
| `bloc_size` | `8` | Secondary | Number of base models (0 to 8) sharing the common residual component. |
| `provider_order_seed` | `None` | Secondary | Optional nonnegative seed permuting output columns identically across splits. |
| `provider_signal_slope` | `1.3` | Secondary | Positive scaling factor on the latent signal entering ordinary base model logits. |

??? note "API reference & reproducibility details"
    - **Scenario ID:** `grouped_rare_event`
    - **Default tensor shape:** `(n_per_split, 8, 2)` · primary metric `brier`
    - **Column identifiers (`model_ids`):** `provider_0`, `provider_1`, `provider_2`, `provider_3`, `provider_4`, `provider_5`, `provider_6`, `provider_7`
    - **Taxonomy tags:** group `grouped_sampling` · Operational stress.
    - **Packaged offline reference:** `load_reference_dataset("grouped_rare_event")` (128 fit / 128 test rows, seed `1729`, archive `reference-v8` — see [Reference Provenance](../reference-provenance.md)).
    - **Implementation:** [fusionbench/scenarios/grouped_rare_event.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/grouped_rare_event.py)

