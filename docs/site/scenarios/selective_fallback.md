# selective_fallback

A reference provider and a fallible provider see the same task. The fallible provider may output a neutral fallback, also used by genuinely uncertain reports. Fallback can depend on hidden difficulty.

Standard panel `standard-v6` · group `context_routing` · `operational_stress`. Default bank has **2 providers** and **2 classes**. The suggested headline metric is `brier`. Provider columns in order are `reference`, `fallible`.

## What this tests

Test whether a method can handle informative missingness. Compare difficulty-dependent and random fallback, with and without the exposed availability flag.

## Oracle

Marginalize latent difficulty and unavailable or genuinely neutral states consistent with the reports. If the availability flag is exposed, condition on it as well.

Both `fit_oracle` and `test_oracle` contain probability arrays with one row per example and one column per class.

## Example draw

![Provider Brier scores and a diagnostic view for selective_fallback](figures/selective_fallback.png)

Default parameters, 4,096 generated rows per split, seed 1729. Left: empirical class-summed Brier loss for each provider on fit and test, plus the test loss of the untrained provider mean. Lower is better. Right: paired mean-fusion and oracle probabilities. The diagonal marks agreement. This is one draw for inspection.

```python
from fusionbench import generate_dataset

bank = generate_dataset("selective_fallback", n_per_split=4_096, seed=1729)
print(bank.meta["effective_parameters"])
```

Load the fixed `reference-v3` bank offline with `load_reference_dataset("selective_fallback")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional display name recorded on the generated dataset. |
| `fallback_rate` | `0.25` | Target fallback probability in [0, 1]. |
| `mechanism` | `"difficulty"` | Use `difficulty` for difficulty-dependent fallback or `random` for random fallback. |
| `expose_flag` | `false` | Add a third report revealing whether the fallible provider returned its fallback. |
| `hard_fraction` | `0.3` | Target proportion of difficult rows, in [0, 1]. |
| `neutral_rate` | `0.2` | Probability in [0, 1] of a neutral vote from an available fallible provider. |

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/selective_fallback.py) · [Scenario catalog](../scenarios.md)
