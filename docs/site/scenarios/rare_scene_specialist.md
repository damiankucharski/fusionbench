# Rare Scene Specialist

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">rare_scene_specialist</span>
  <span class="fb-badge">Grouped Sampling</span>
  <span class="fb-badge">8 base models · Binary (2 classes)</span>
  <span class="fb-badge fb-badge--muted">Latent diagnostic only</span>
</div>

<p class="fb-lead" markdown="1">Grouped rare event control where one model is exact on 20% of scenes and equal to peers elsewhere.</p>

Isolates specialisation at the scene level without confounding from heterogeneity or error correlation across models. All eight models have identical marginal noise scales and independent residuals (`common_error_share=0.0`), except that one hidden model (`provider_3`) outputs the exact latent event probability on a random 20% of scenes. Because active scenes are rare and unlabeled, small fitting sets contain only a handful of specialist scenes, making it hard to identify and weight the specialist reliably.

## Generative Model & Bayes Oracle

Specialisation of `grouped_rare_event` with `heterogeneity=0.0`, `common_error_share=0.0`, `specialist_strength=1.0`, and `specialist_rate=0.20`. On active scenes, the logit of model 3 (`provider_3`) equals the exact generating logit $1.8\,\xi_i$; on all other scenes, all eight models are identically distributed.

| Model columns | Role in the ensemble pool |
| --- | --- |
| `provider_3` | Specialist emitting exact latent probabilities on $20\%$ of scenes; matches peers elsewhere. |
| `provider_0..2`, `provider_4..7` | Seven homogeneous independent base models. |

**Bayes-optimal fusion rule**

No closed-form posterior conditioned on the predicted probabilities is stored in `Dataset` because membership
in active scenes is private. Evaluate on held-out independent scenes and inspect performance stratified by
`specialist_region`.

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/rare_scene_specialist.png" alt="Rare Scene Specialist diagnostic figure">
  <figcaption markdown="1">**Left:** Shaded bands mark whole scenes where the hidden specialist activates; errors fluctuate sharply across scenes rather than rows. **Middle:** Held-out Brier loss for the best single model selected on the fitting split, simple averaging, Top-N, Caruana selection, logistic stacking, and gradient-boosted stacking. **Right:** Sweeping `specialist_rate` shows how the reference baselines respond across controlled parameter values. Evaluated on 1,024 fit / 1,024 test instances (seed 1729).</figcaption>
</figure>

| Method | Models used | Fit Brier ↓ | Test Brier ↓ |
| --- | ---: | ---: | ---: |
| Best single (provider_7) | `1 / 8` | `0.1450` | `0.1756` |
| Simple average | `8 / 8` | `0.1230` | `0.1422` |
| Top-N (Brier) | `8 / 8` | `0.1230` | `0.1422` |
| Caruana (Brier) | `7 / 8` | `0.1218` | `0.1392` |
| Stacking LR | `8 / 8` | `0.1031` | `0.1342` |
| Stacking GBDT | `8 / 8` | `0.0803` | `0.1310` |

## Controlled Interventions

Reduce `specialist_rate` (for example, to `0.05`) or increase `scene_size` to test whether a fusion method still detects and preserves the specialist when only one or two active scenes appear during fitting.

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
    - **Packaged offline reference:** `load_reference_dataset("rare_scene_specialist")` (128 fit / 128 test rows, seed `1729`, archive `reference-v6` — see [Reference Provenance](../reference-provenance.md)).
    - **Implementation:** [fusionbench/scenarios/grouped_rare_event.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/grouped_rare_event.py)

