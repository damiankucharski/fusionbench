# Shared Error Bloc

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">shared_error_bloc</span>
  <span class="fb-badge">Grouped Sampling</span>
  <span class="fb-badge">8 base models · Binary (2 classes)</span>
  <span class="fb-badge fb-badge--oracle">Bayes oracle by quadrature</span>
</div>

<p class="fb-lead" markdown="1">Six classifiers share most of their noise. Two equally accurate classifiers have independent noise.</p>

Six similar predictions can look like strong evidence even when they reflect a single shared error. Individual accuracy gives no reason to favour one model over another here. Can a fusion method recognise which models contribute independent evidence from a small sample of scenes?

## Generative Model & Bayes Oracle

Start with [Grouped Rare Event](grouped_rare_event.md), set all noise scales to one
(`heterogeneity=0.0`) and disable the specialist (`specialist_strength=0.0`).
Two distinct parameters default to 0.85. `common_error_share` controls the fraction of noise
variance shared by the first six models on a row. `scene_error_share` controls the fraction
that persists across rows of a scene for any one model.

| Model columns | Role in the ensemble pool |
| --- | --- |
| `provider_0` … `provider_5` | The six models in the correlated group in the default column order. |
| `provider_6`, `provider_7` | Their residuals are independent of one another and of the group. All eight models observe the same signal. |

**Bayes-optimal fusion rule**

With no specialist effect, the oracle needs only one Gaussian conditional distribution for the
hidden signal $\xi$ given the eight logits on a row. It accounts for their covariance and integrates
$\sigma(1.8\,\xi)$ by Gauss–Hermite quadrature. It never observes the signal itself.

At these equal noise scales, a group of $b$ models with residual correlation $\rho$ provides
$b/[1+(b-1)\rho]$ times as much precision about $\xi$ as one model. For six models at
$\rho=0.85$, that is about **1.14 independent models**. Each of the other two contributes one.

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/shared_error_bloc.png" alt="Shared Error Bloc diagnostic figure">
  <figcaption markdown="1">**Left:** Pairwise correlation within each class separates the six-model shared error bloc from the two independent models. **Middle:** Held-out Brier loss for the best single model selected on the fitting split, simple averaging, Top-N, Caruana selection, logistic stacking, gradient-boosted stacking, and the Bayes oracle. **Right:** Sweeping `common_error_share` shows how each reference baseline tracks or diverges from the Bayes oracle. Evaluated on 1,024 fit / 1,024 test instances (seed 1729).</figcaption>
</figure>

| Method | Models used | Test Brier ↓ | Excess over Oracle |
| --- | ---: | ---: | ---: |
| Best single (provider_7) | `1 / 8` | `0.1756` | `+0.0406` |
| Simple average | `8 / 8` | `0.1628` | `+0.0278` |
| Top-N (Brier) | `3 / 8` | `0.1575` | `+0.0225` |
| Caruana (Brier) | `5 / 8` | `0.1541` | `+0.0191` |
| Stacking LR | `8 / 8` | `0.1418` | `+0.0067` |
| Stacking GBDT | `8 / 8` | `0.1440` | `+0.0089` |
| Bayes oracle | `8 / 8` | `0.1350` | — |

## Controlled Interventions

Sweep `bloc_size` from `0` (independent residuals across models) to `6` or `8`. Check how much of the change in loss is also present in the oracle. The oracle can lose information as the group grows, even though individual model quality stays fixed in the population.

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
    - **Packaged offline reference:** `load_reference_dataset("shared_error_bloc")` (128 fit / 128 test rows, seed `1729`, archive `reference-v8` — see [Reference Provenance](../reference-provenance.md)).
    - **Implementation:** [fusionbench/scenarios/grouped_rare_event.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/grouped_rare_event.py)

