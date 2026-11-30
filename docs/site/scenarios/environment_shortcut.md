# environment_shortcut

A stable vote and a shortcut vote predict the binary label. The shortcut can align with, ignore or oppose the label in three environments. Fit and test mix those environments differently.

Standard panel `standard-v6` · group `transfer_shift` · `operational_stress`. Default bank has **2 providers** and **2 classes**. The suggested headline metric is `brier`. Provider columns in order are `stable`, `shortcut`.

## What this tests

Compare stationary and shifted mixtures to separate ordinary selection error from failure caused by changes in the shortcut’s reliability.

## Oracle

Condition on the two reports and average over the current split’s environment mixture. The target mixture is known to the generator.

Both `fit_oracle` and `test_oracle` contain probability arrays with one row per example and one column per class.

## Example draw

![Provider Brier scores and a diagnostic view for environment_shortcut](figures/environment_shortcut.png)

Default parameters, 4,096 generated rows per split, seed 1729. Left: empirical class-summed Brier loss for each provider on fit and test, plus the test loss of the untrained provider mean. Lower is better. Right: paired mean-fusion and oracle probabilities. The diagonal marks agreement. This is one draw for inspection.

```python
from fusionbench import generate_dataset

bank = generate_dataset("environment_shortcut", n_per_split=4_096, seed=1729)
print(bank.meta["effective_parameters"])
```

Load the fixed `reference-v3` bank offline with `load_reference_dataset("environment_shortcut")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional display name recorded on the generated dataset. |
| `fit_mix` | `[0.8, 0.1, 0.1]` | Fit mixture weights for aligned, random and reversed shortcut environments, in that order. Supply three probabilities that sum to one. |
| `test_mix` | `[0.1, 0.1, 0.8]` | Test mixture weights for the same three environments. |
| `stable_accuracy` | `0.75` | Stable provider accuracy in every environment, in [0.5, 1]. |
| `shortcut_accuracy` | `0.9` | Shortcut accuracy in the aligned environment, in [0.5, 1]. Reversed accuracy is one minus this value. |
| `stable_only` | `false` | Replace shortcut reports with 0.5 while retaining the same provider axes. |

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/environment_shortcut.py) · [Scenario catalog](../scenarios.md)
