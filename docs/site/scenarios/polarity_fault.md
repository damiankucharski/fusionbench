# polarity_fault

One detector occasionally flips its evidence sign. The other six provide stable Gaussian evidence with a common noise component.

Standard panel `standard-v6` · group `error_dependence` · `operational_stress`. Default bank has **7 providers** and **2 classes**. The suggested headline metric is `brier`. Provider columns in order are `unstable`, `stable_1`, `stable_2`, `stable_3`, `stable_4`, `stable_5`, `stable_6`.

## What this tests

Test how a method treats a very confident report that can have the wrong polarity. Sweep fault frequency separately from the stable block’s correlation.

## Oracle

Use the sign-flip mixture likelihood for the faulty source plus the Gaussian discriminant for the stable block. The faulty source’s log evidence is bounded when flips can occur.

Both `fit_oracle` and `test_oracle` contain probability arrays with one row per example and one column per class.

## Example draw

![Provider Brier scores and a diagnostic view for polarity_fault](figures/polarity_fault.png)

Default parameters, 4,096 generated rows per split, seed 1729. Left: empirical class-summed Brier loss for each provider on fit and test, plus the test loss of the untrained provider mean. Lower is better. Right: paired mean-fusion and oracle probabilities. The diagonal marks agreement. This is one draw for inspection.

```python
from fusionbench import generate_dataset

bank = generate_dataset("polarity_fault", n_per_split=4_096, seed=1729)
print(bank.meta["effective_parameters"])
```

Load the fixed `reference-v1` bank offline with `load_reference_dataset("polarity_fault")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional display name recorded on the generated dataset. |
| `fault_rate` | `0.1` | Probability that the unstable provider reverses the sign of its evidence. |
| `correlation` | `0.65` | Pairwise noise correlation among the six stable providers. |

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/polarity.py) · [Scenario catalog](../scenarios.md)
