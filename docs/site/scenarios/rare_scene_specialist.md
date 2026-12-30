# Rare Scene Specialist

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">rare_scene_specialist</span>
  <span class="fb-badge">Grouped Sampling</span>
  <span class="fb-badge">8 base models · Binary (2 classes)</span>
  <span class="fb-badge fb-badge--oracle">Bayes oracle by quadrature</span>
</div>

<p class="fb-lead" markdown="1">One model reports the true event probability on 20% of scenes. Which scenes are they?</p>

A specialist that helps occasionally can be hard to identify in a small fitting sample. Even if we know which model it is, we still need to decide how much to trust it on each new example. An exact event probability can be close to 0.5, so the specialist can still predict the wrong label.

## Generative Model & Bayes Oracle

This variant of [Grouped Rare Event](grouped_rare_event.md) uses equal noise scales and
independent residuals across models. A random 20% of scenes activate model 3 as a specialist.
On every row in such a scene it reports $\sigma(1.8\,\xi_i)$ exactly. Elsewhere all eight models
follow the same reporting rule.

| Model columns | Role in the ensemble pool |
| --- | --- |
| `provider_3` | Specialist in the default column order. |
| `provider_0..2`, `provider_4..7` | Seven models observing the same signal with independent noise across models. |

**Bayes-optimal fusion rule**

Let $w$ be the probability that the specialist is active given the eight reports on **this row**.
The oracle infers $w$ by comparing how likely those reports are under the two states. On the active
branch the specialist's positive-class probability $p_3$ reveals the event probability exactly.
On the inactive branch, the oracle computes $q_0$ by integrating over the unobserved signal
with Gauss–Hermite quadrature. The result at `specialist_strength=1.0` is
$w p_3 + (1-w)q_0$. With a weaker specialist both branches may require integration.

Use `specialist_region` to break down test scores after prediction. Feeding this flag or other
rows from the same scene to the rule would give it information outside this oracle's inputs.

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/rare_scene_specialist.png" alt="Rare Scene Specialist diagnostic figure">
  <figcaption markdown="1">**Left:** Shaded bands mark whole scenes where the hidden specialist activates; errors fluctuate sharply across scenes rather than rows. **Middle:** Held-out Brier loss for the best single model selected on the fitting split, simple averaging, Top-N, Caruana selection, logistic stacking, gradient-boosted stacking, and the Bayes oracle. **Right:** Sweeping `specialist_rate` shows how each reference baseline tracks or diverges from the Bayes oracle. Evaluated on 1,024 fit / 1,024 test instances (seed 1729).</figcaption>
</figure>

| Method | Models used | Test Brier ↓ | Excess over Oracle |
| --- | ---: | ---: | ---: |
| Best single (provider_7) | `1 / 8` | `0.1756` | `+0.0459` |
| Simple average | `8 / 8` | `0.1422` | `+0.0124` |
| Top-N (Brier) | `8 / 8` | `0.1422` | `+0.0124` |
| Caruana (Brier) | `7 / 8` | `0.1392` | `+0.0094` |
| Stacking LR | `8 / 8` | `0.1342` | `+0.0045` |
| Stacking GBDT | `8 / 8` | `0.1310` | `+0.0013` |
| Bayes oracle | `8 / 8` | `0.1298` | — |

## Controlled Interventions

At `specialist_rate=0.05` and 16 fitting scenes, the probability of seeing no active scene is $0.95^{16} \approx 44\%$. Compare runs with and without active fitting scenes on fresh test scenes.

```python
from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.methods.averaging import SimpleAverage, TopN
from fusionbench.methods.stacking import StackingLR

baselines = [SimpleAverage(), TopN(metric="brier"), StackingLR(c_value=1.0)]

default_bank = generate_dataset("rare_scene_specialist", n_per_split=1_024, seed=1729)
variant_bank = generate_dataset("rare_scene_specialist", n_per_split=1_024, seed=1729, specialist_rate=0.05)

for label, ds in [("Default", default_bank), ("Very rare specialist scenes (5%)", variant_bank)]:
    res = evaluate_dataset(ds, baselines)
    print(f"=== {label} ===")
    print(res[["method", "fit_brier", "test_brier"]].to_string(index=False))
```

| Parameter | Default | Role | Effect |
| --- | --- | --- | --- |
| `specialist_rate` | `0.2` | **Primary** | Probability in [0, 1] that an entire scene activates the specialist. |
| `specialist_strength` | `1.0` | **Primary** | Interpolation weight in [0, 1] pulling the logit of the specialist toward the true latent logit on active scenes. |
| `scene_size` | `8` | **Primary** | Number of correlated instances drawn per independent scene (positive integer). |
| `event_offset` | `2.0` | Secondary | Constant subtracted from the latent logit signal; larger values reduce positive prevalence. |
| `heterogeneity` | `0.0` | Secondary | Spread in [0, 1] of residual noise scales across the eight base models (0.0 gives equal scales). |
| `common_error_share` | `0.0` | Secondary | Fraction in [0, 1] of residual variance shared across models in the correlated bloc. |
| `scene_error_share` | `0.85` | Secondary | Fraction in [0, 1] of residual variance persisted across all instances belonging to the same scene. |
| `bloc_size` | `8` | Secondary | Number of base models (0 to 8) sharing the common residual component. |
| `provider_order_seed` | `None` | Secondary | Optional nonnegative seed permuting output columns identically across splits. |
| `provider_signal_slope` | `1.3` | Secondary | Positive scaling factor on the latent signal entering ordinary base model logits. |

??? note "API reference & reproducibility details"
    - **Scenario ID:** `rare_scene_specialist`
    - **Default tensor shape:** `(n_per_split, 8, 2)` · primary metric `brier`
    - **Column identifiers (`model_ids`):** `provider_0`, `provider_1`, `provider_2`, `provider_3`, `provider_4`, `provider_5`, `provider_6`, `provider_7`
    - **Taxonomy tags:** group `grouped_sampling` · Operational stress.
    - **Packaged offline reference:** `load_reference_dataset("rare_scene_specialist")` (128 fit / 128 test rows, seed `1729`, archive `reference-v8` — see [Reference Provenance](../reference-provenance.md)).
    - **Implementation:** [fusionbench/scenarios/grouped_rare_event.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/grouped_rare_event.py)

