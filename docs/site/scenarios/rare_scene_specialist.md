# A specialist that shines on a few whole scenes

One of eight models gives the true event probability on its specialist scenes. Which scenes activate it is hidden from the fusion method.

At the default activation rate of 20%, a small fitting set may contain only a handful of specialist scenes. Eight patches from one such scene show the advantage repeatedly, but only in one setting.

## Try it

Vary the number of independent fitting scenes and the specialist rate. Check whether a gain survives on fresh scenes.

```python
from fusionbench import generate_dataset

bank = generate_dataset("rare_scene_specialist", n_per_split=4_096, seed=1729)
variant = generate_dataset("rare_scene_specialist", n_per_split=4_096, seed=1729, specialist_rate=0.05)

# First case in the modified dataset. Rows are models and columns are classes.
print(variant.test_preds[0].round(2))
print("Observed class:", variant.test_y[0])
```

## What happens on a sample of 4,096 cases?

![A specialist that shines on a few whole scenes. Provider scores and the scenario diagnostic.](figures/rare_scene_specialist.png)

On the left, the dots and crosses show how well each model predicted the labels on the fitting and test examples. Lower scores are better (class-summed Brier loss). The dashed line gives the test score for the simple average of the models.

On the right, each scene is counted once. The first bar counts scenes with few or no positive cases. Bars farther right identify scenes where the event is more common.

The sample uses the default settings and seed 1729.

## How the generator works

A grouped rare-event control with equal residual scales and no common residual across providers at defaults. One designated provider reports the exact latent event probability on a minority of scenes.

No report-conditioned oracle is exposed in Dataset. The specialist’s exact latent event probability applies only on its active scenes, and the active region is private.

The dataset stores `None` in `fit_oracle` and `test_oracle`. Use the held-out labels to score your method.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional name for this dataset. |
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

## Dataset reference

Scenario ID: `rare_scene_specialist`. The default configuration has 8 models and 2 classes. The benchmark reports `brier` as its primary metric. The provider columns are `provider_0`, `provider_1`, `provider_2`, `provider_3`, `provider_4`, `provider_5`, `provider_6`, `provider_7`.

Standard panel `standard-v6` · group `grouped_sampling` · `operational_stress`.

Load the fixed `reference-v6` bank offline with `load_reference_dataset("rare_scene_specialist")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/grouped_rare_event.py) · [Scenario catalog](../scenarios.md)
