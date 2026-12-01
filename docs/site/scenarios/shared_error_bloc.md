# Shared Error Bloc

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">shared_error_bloc</span>
  <span class="fb-badge">Grouped Sampling</span>
  <span class="fb-badge">8 base models · Binary (2 classes)</span>
  <span class="fb-badge fb-badge--muted">Latent diagnostic only</span>
</div>

<p class="fb-lead" markdown="1">Grouped rare event control isolating a six-model correlated error bloc at equal marginal quality.</p>

Isolates error correlation across models inside rare event data grouped by scene. Setting `heterogeneity=0.0` and `specialist_strength=0.0` removes quality spread and scene specialisation, leaving six models sharing 85% of their residual variance (`common_error_share=0.85`) alongside two independent models of identical marginal accuracy. Tests whether a fusion method discounts the redundant bloc without overfitting scarce scenes.

## Generative Model & Bayes Oracle

Specialisation of `grouped_rare_event` with equal marginal noise scales (`heterogeneity=0.0`, so $d_m = 1$ for all $m$), no hidden specialist (`specialist_strength=0.0`), `bloc_size=6`, and `common_error_share=0.85` inside the first six latent models (while preserving `scene_error_share=0.85` across rows within each scene).

| Model columns | Role in the ensemble pool |
| --- | --- |
| `provider_0` … `provider_5` | Six models of equal quality sharing $85\%$ of their residual variance across scenes. |
| `provider_6`, `provider_7` | Two independent models with the exact same marginal noise scale. |

**Bayes-optimal fusion rule**

No closed-form posterior conditioned on the predicted probabilities is exposed in `Dataset`; evaluate on
held-out independent scenes using Brier loss and compare against unweighted averaging and regularised stacking.

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/shared_error_bloc.png" alt="Shared Error Bloc diagnostic figure">
  <figcaption markdown="1">**Left:** Pairwise correlation within each class separates the six-model shared error bloc from the two independent models. **Middle:** Held-out Brier loss for the best single model selected on the fitting split, simple averaging, Top-N, Caruana selection, logistic stacking, and gradient-boosted stacking. **Right:** Sweeping `common_error_share` shows how the reference baselines respond across controlled parameter values. Evaluated on 1,024 fit / 1,024 test instances (seed 1729).</figcaption>
</figure>

| Method | Models used | Fit Brier ↓ | Test Brier ↓ |
| --- | ---: | ---: | ---: |
| Best single (provider_7) | `1 / 8` | `0.1450` | `0.1756` |
| Simple average | `8 / 8` | `0.1419` | `0.1628` |
| Top-N (Brier) | `3 / 8` | `0.1325` | `0.1575` |
| Caruana (Brier) | `5 / 8` | `0.1313` | `0.1541` |
| Stacking LR | `8 / 8` | `0.1159` | `0.1418` |
| Stacking GBDT | `8 / 8` | `0.0936` | `0.1440` |

## Controlled Interventions

Sweep `bloc_size` from `0` (all independent) to `6` or `8` while keeping individual model quality unchanged to isolate the interaction between scene clustering and redundancy across models.

```python
from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.methods.averaging import SimpleAverage, TopN
from fusionbench.methods.stacking import StackingLR

baselines = [SimpleAverage(), TopN(metric="brier"), StackingLR(c_value=1.0)]

default_bank = generate_dataset("shared_error_bloc", n_per_split=1_024, seed=1729)
variant_bank = generate_dataset("shared_error_bloc", n_per_split=1_024, seed=1729, bloc_size=2)

for label, ds in [("Default", default_bank), ("Small bloc of two models (bloc_size=2)", variant_bank)]:
    res = evaluate_dataset(ds, baselines)
    print(f"=== {label} ===")
    print(res[["method", "fit_brier", "test_brier"]].to_string(index=False))
```

| Parameter | Default | Role | Effect |
| --- | --- | --- | --- |
| `bloc_size` | `6` | **Primary** | Number of base models (0 to 8) sharing the common residual component. |
| `common_error_share` | `0.85` | **Primary** | Fraction in [0, 1] of residual variance shared across models in the correlated bloc. |
| `scene_size` | `8` | Secondary | Number of correlated instances drawn per independent scene (positive integer). |
| `event_offset` | `2.0` | Secondary | Constant subtracted from the latent logit signal; larger values reduce positive prevalence. |
| `heterogeneity` | `0.0` | Secondary | Spread in [0, 1] of residual noise scales across the eight base models (0.0 gives equal scales). |
| `specialist_strength` | `0.0` | Secondary | Interpolation weight in [0, 1] pulling the logit of the specialist toward the true latent logit on active scenes. |
| `specialist_rate` | `0.2` | Secondary | Probability in [0, 1] that an entire scene activates the specialist. |
| `scene_error_share` | `0.85` | Secondary | Fraction in [0, 1] of residual variance persisted across all instances belonging to the same scene. |
| `provider_order_seed` | `None` | Secondary | Optional nonnegative seed permuting output columns identically across splits. |
| `provider_signal_slope` | `1.3` | Secondary | Positive scaling factor on the latent signal entering ordinary base model logits. |

??? note "API reference & reproducibility details"
    - **Scenario ID:** `shared_error_bloc`
    - **Default tensor shape:** `(n_per_split, 8, 2)` · primary metric `brier`
    - **Column identifiers (`model_ids`):** `provider_0`, `provider_1`, `provider_2`, `provider_3`, `provider_4`, `provider_5`, `provider_6`, `provider_7`
    - **Taxonomy tags:** group `grouped_sampling` · Operational stress.
    - **Packaged offline reference:** `load_reference_dataset("shared_error_bloc")` (128 fit / 128 test rows, seed `1729`, archive `reference-v6` — see [Reference Provenance](../reference-provenance.md)).
    - **Implementation:** [fusionbench/scenarios/grouped_rare_event.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/grouped_rare_event.py)

