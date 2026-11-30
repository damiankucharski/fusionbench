# cloned_shortcut

Two stable reports compete with six shortcut reports that can share a common vote. At test time the common shortcut can reverse.

Standard panel `standard-v6` · group `transfer_shift` · `operational_stress`. Default bank has **8 providers** and **2 classes**. The suggested headline metric is `brier`. Provider columns in order are `stable_0`, `stable_1`, `shortcut_0`, `shortcut_1`, `shortcut_2`, `shortcut_3`, `shortcut_4`, `shortcut_5`.

## What this tests

Separate repeated shortcut evidence from the effect of test reversal. Set clone probability or reversal probability to zero for controls on the corresponding mechanism.

## Oracle

Use split-specific likelihoods for the stable and joint shortcut votes. Treat repeated votes as dependent observations.

Both `fit_oracle` and `test_oracle` contain probability arrays with one row per example and one column per class.

## Example draw

![Provider Brier scores and a diagnostic view for cloned_shortcut](figures/cloned_shortcut.png)

Default parameters, 4,096 generated rows per split, seed 1729. Left: empirical class-summed Brier loss for each provider on fit and test, plus the test loss of the untrained provider mean. Lower is better. Right: paired mean-fusion and oracle probabilities. The diagonal marks agreement. This is one draw for inspection.

```python
from fusionbench import generate_dataset

bank = generate_dataset("cloned_shortcut", n_per_split=4_096, seed=1729)
print(bank.meta["effective_parameters"])
```

Load the fixed `reference-v4` bank offline with `load_reference_dataset("cloned_shortcut")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional display name recorded on the generated dataset. |
| `clone_probability` | `1.0` | Probability in [0, 1] that a shortcut provider reports the common shortcut vote. |
| `test_reversal_probability` | `1.0` | Probability in [0, 1] of reversing the common shortcut at test time. |

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/cloned_shortcut.py) · [Scenario catalog](../scenarios.md)
