# rare_scene_specialist

A grouped rare-event control with equal residual scales and no common residual across providers at defaults. One designated provider reports the exact latent event probability on a minority of scenes.

Standard panel `standard-v6` · group `grouped_sampling` · `operational_stress`. Default bank has **8 providers** and **2 classes**. The suggested headline metric is `brier`. Provider columns in order are `provider_0`, `provider_1`, `provider_2`, `provider_3`, `provider_4`, `provider_5`, `provider_6`, `provider_7`.

## What this tests

Test whether the fit bank contains enough independent specialist scenes to discover a conditional advantage.

## Oracle

No report-conditioned oracle is exposed in Dataset. The specialist’s exact latent event probability applies only on its active scenes, and the active region is private.

Both `fit_oracle` and `test_oracle` are `None`.

## Example draw

![Provider Brier scores and a diagnostic view for rare_scene_specialist](figures/rare_scene_specialist.png)

Default parameters, 4,096 generated rows per split, seed 1729. Left: empirical class-summed Brier loss for each provider on fit and test, plus the test loss of the untrained provider mean. Lower is better. Right: observed positive fraction in each test scene. Each scene contributes once. This is one draw for inspection.

```python
from fusionbench import generate_dataset

bank = generate_dataset("rare_scene_specialist", n_per_split=4_096, seed=1729)
print(bank.meta["effective_parameters"])
```

Load the fixed `reference-v6` bank offline with `load_reference_dataset("rare_scene_specialist")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional display name recorded on the generated dataset. |
| `scene_size` | `8` | Rows per scene, a positive integer. The final scene can be incomplete. |
| `event_offset` | `2.0` | Finite shift subtracted from the latent signal. Larger values make positive events rarer. |
| `heterogeneity` | `0.0` | Spread in [0, 1] of residual noise scales across providers. Zero gives equal scales. |
| `common_error_share` | `0.0` | Fraction in [0, 1] of residual variance shared among providers in the bloc. |
| `specialist_strength` | `1.0` | Interpolation weight in [0, 1] toward the true event logit on specialist scenes. |
| `specialist_rate` | `0.2` | Probability in [0, 1] that a scene activates the specialist. |
| `scene_error_share` | `0.85` | Fraction in [0, 1] of residual variance shared by rows in the same scene. |
| `bloc_size` | `8` | Number of providers at the start of the latent provider order sharing the common error, from zero to eight. |
| `provider_order_seed` | `null` | Nonnegative seed that permutes provider columns. Null preserves their original order. |
| `provider_signal_slope` | `1.3` | Positive finite scale for the signal in the ordinary provider logits. |

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/grouped_rare_event.py) · [Scenario catalog](../scenarios.md)
