# When several models miss the same scene

Eight models predict rare events in groups of related rows. By default six models share much of the same error. The other two provide a comparison outside that group.

A scene-level disturbance can move several models in the same direction on several rows. That can look like agreement among models and repeated confirmation across rows, even though both have a common source.

## Try it

Vary how many models share the error while keeping their individual noise scales equal. Inspect test loss by scene as well as across all rows.

```python
from fusionbench import generate_dataset

bank = generate_dataset("shared_error_bloc", n_per_split=4_096, seed=1729)
variant = generate_dataset("shared_error_bloc", n_per_split=4_096, seed=1729, bloc_size=2)

# First case in the modified dataset. Rows are models and columns are classes.
print(variant.test_preds[0].round(2))
print("Observed class:", variant.test_y[0])
```

## What happens on a sample of 4,096 cases?

![When several models miss the same scene. Provider scores and the scenario diagnostic.](figures/shared_error_bloc.png)

On the left, the dots and crosses show how well each model predicted the labels on the fitting and test examples. Lower scores are better (class-summed Brier loss). The dashed line gives the test score for the simple average of the models.

On the right, each scene is counted once. The first bar counts scenes with few or no positive cases. Bars farther right identify scenes where the event is more common.

The sample uses the default settings and seed 1729.

## How the generator works

A grouped rare-event control with equal residual scales, no active specialist, and shared errors among the first six latent providers at defaults.

No report-conditioned oracle is exposed in Dataset. The latent event probability from sample depends on the unobserved signal.

The dataset stores `None` in `fit_oracle` and `test_oracle`. Use the held-out labels to score your method.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional name for this dataset. |
| `scene_size` | `8` | Rows per scene, a positive integer. The final scene can be incomplete. |
| `event_offset` | `2.0` | Finite shift subtracted from the latent signal. Larger values make positive events rarer. |
| `heterogeneity` | `0.0` | Spread in [0, 1] of residual noise scales across providers. Zero gives equal scales. |
| `common_error_share` | `0.85` | Fraction in [0, 1] of residual variance shared among providers in the bloc. |
| `specialist_strength` | `0.0` | Interpolation weight in [0, 1] toward the true event logit on specialist scenes. |
| `specialist_rate` | `0.2` | Probability in [0, 1] that a scene activates the specialist. |
| `scene_error_share` | `0.85` | Fraction in [0, 1] of residual variance shared by rows in the same scene. |
| `bloc_size` | `6` | Number of providers at the start of the latent provider order sharing the common error, from zero to eight. |
| `provider_order_seed` | `null` | Nonnegative seed that permutes provider columns. Null preserves their original order. |
| `provider_signal_slope` | `1.3` | Positive finite scale for the signal in the ordinary provider logits. |

## Dataset reference

Scenario ID: `shared_error_bloc`. The default configuration has 8 models and 2 classes. The benchmark reports `brier` as its primary metric. The provider columns are `provider_0`, `provider_1`, `provider_2`, `provider_3`, `provider_4`, `provider_5`, `provider_6`, `provider_7`.

Standard panel `standard-v6` · group `grouped_sampling` · `operational_stress`.

Load the fixed `reference-v6` bank offline with `load_reference_dataset("shared_error_bloc")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/grouped_rare_event.py) · [Scenario catalog](../scenarios.md)
