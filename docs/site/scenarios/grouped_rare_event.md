# Grouped Rare Event

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">grouped_rare_event</span>
  <span class="fb-badge">Grouped Sampling</span>
  <span class="fb-badge">8 base models · Binary (2 classes)</span>
  <span class="fb-badge fb-badge--muted">Latent diagnostic only</span>
</div>

<p class="fb-lead" markdown="1">Rare events grouped into scenes that share signal, correlated residuals, and occasional scene specialists.</p>

Captures the statistical reality of medical imaging and remote sensing segmentation (such as STARCOP methane plumes), where hundreds of rows originate from far fewer independent scenes. At `scene_size=8`, 128 fitting rows represent only 16 independent scenes; combined with rare positives, heterogeneous noise, shared errors, and a specialist active on 20% of scenes, validation at the row level drastically underestimates selection uncertainty.

## Generative Model & Bayes Oracle

Group instances into scenes $g(i) = \lfloor i / L \rfloor$ of length $L = \text{scene\_size}$. Draw independent standard normal scene and row signals $u_g, v_i \sim \mathcal{N}(0, 1)$ to form the latent logit $\xi_i$ and binary label $Y_i$:

$$
\xi_i = 0.9\, u_{g(i)} + 0.8\, v_i - \text{event\_offset}, \qquad
Y_i \sim \operatorname{Bernoulli}\!\bigl(\sigma(1.8\,\xi_i)\bigr).
$$

Each of the eight base models emits $p_{i,m} = \sigma(\beta\,\xi_i + \sigma_{\text{res}}\, d_m\, e_{i,m})$, where $\beta = \text{provider\_signal\_slope} = 1.3$, $\sigma_{\text{res}} = \sqrt{0.5^2 + 0.5^2 + 0.85^2 + 0.5^2} \approx 1.21$ is the baseline noise scale, $d_m$ are normalised relative noise scales spread by `heterogeneity` $= 0.50$, and $e_{i,m}$ is a unit-variance Gaussian residual combining scene persistence (`scene_error_share` $= 0.85$) and cross-model bloc correlation (`common_error_share` $= 0.35$). On a random 20% of scenes, model 3 (`provider_3`) is pulled toward the true logit $1.8\,\xi_i$ with weight `specialist_strength` $= 0.75$.

| Model columns | Role in the ensemble pool |
| --- | --- |
| `provider_0` … `provider_7` | Eight heterogeneous classifiers sharing errors across rows of a scene and across models; column 3 (`provider_3`) acts as a hidden specialist on selected scenes. |

**Bayes-optimal fusion rule**

No closed-form Bayes posterior conditioned on the predicted probabilities is stored in `Dataset` because the
latent scene signal and active scene indicator are unobserved. The exact latent event probability
$\sigma(1.8\,\xi_i)$ and `scene_id` groupings are available in generator metadata for resampling by scene
and conditional risk diagnostics.

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/grouped_rare_event.png" alt="Grouped Rare Event diagnostic figure">
  <figcaption markdown="1">**Left:** Shaded bands mark whole scenes where the hidden specialist activates; errors fluctuate sharply across scenes rather than rows. **Middle:** Held-out Brier loss for the best single model selected on the fitting split, simple averaging, Top-N, Caruana selection, logistic stacking, and gradient-boosted stacking. **Right:** Sweeping `scene_error_share` shows how the reference baselines respond across controlled parameter values. Evaluated on 1,024 fit / 1,024 test instances (seed 1729).</figcaption>
</figure>

| Method | Models used | Fit Brier ↓ | Test Brier ↓ |
| --- | ---: | ---: | ---: |
| Best single (provider_0) | `1 / 8` | `0.1246` | `0.1469` |
| Simple average | `8 / 8` | `0.1342` | `0.1539` |
| Top-N (Brier) | `2 / 8` | `0.1199` | `0.1404` |
| Caruana (Brier) | `2 / 8` | `0.1199` | `0.1405` |
| Stacking LR | `8 / 8` | `0.1067` | `0.1382` |
| Stacking GBDT | `8 / 8` | `0.0838` | `0.1345` |

## Controlled Interventions

With 256 fitting reports, eight scenes give 32 reports per scene, whereas 128 scenes give two reports per scene. Use `paired_scene_layouts` to compare both designs on the same independent test scenes. Each source scene contributes the same first two reports wherever it appears. To see the effect on a method, compare its test Brier across layouts and repeat the comparison across independent seeds. [Paired scene layouts](../datasets.md#varying-the-number-of-fitting-scenes)

```python
from fusionbench import evaluate_dataset
from fusionbench.interventions import paired_scene_layouts
from fusionbench.methods.averaging import SimpleAverage, TopN
from fusionbench.methods.stacking import StackingLR

banks = paired_scene_layouts("grouped_rare_event", [8, 32, 128], fit_n=256, seed=1729)
for scene_count, bank in banks.items():
    methods = [SimpleAverage(), TopN(metric="brier"), StackingLR(c_value=1.0)]
    result = evaluate_dataset(bank, methods)
    print(scene_count, result[["method", "test_brier"]].to_string(index=False))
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
    - **Packaged offline reference:** `load_reference_dataset("grouped_rare_event")` (128 fit / 128 test rows, seed `1729`, archive `reference-v6` — see [Reference Provenance](../reference-provenance.md)).
    - **Implementation:** [fusionbench/scenarios/grouped_rare_event.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/grouped_rare_event.py)

