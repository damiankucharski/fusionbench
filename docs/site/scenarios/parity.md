# parity

A balanced pair of latent bits determines the label by XOR. Detectors report each bit separately. With balanced bits, a detector of either bit alone has no marginal label information.

Standard panel `standard-v6` · group `structured_rules` · `capability_probe`. Default bank has **4 providers** and **2 classes**. The suggested headline metric is `macro_f1`. Provider columns in order are `c0_d0`, `c0_d1`, `c1_d0`, `c1_d1`.

## What this tests

Test interaction discovery when ranking the providers one at a time cannot identify the useful combination. Weaken only the second bit to vary the information in the interaction.

## Oracle

For bit posteriors a and b, evaluate a(1 − b) + (1 − a)b.

Both `fit_oracle` and `test_oracle` contain probability arrays with one row per example and one column per class.

## Example draw

![Provider Brier scores and a diagnostic view for parity](figures/parity.png)

Default parameters, 4,096 generated rows per split, seed 1729. Left: empirical class-summed Brier loss for each provider on fit and test, plus the test loss of the untrained provider mean. Lower is better. Right: paired mean-fusion and oracle probabilities. The diagonal marks agreement. This is one draw for inspection.

```python
from fusionbench import generate_dataset

bank = generate_dataset("parity", n_per_split=4_096, seed=1729)
print(bank.meta["effective_parameters"])
```

Load the fixed `reference-v1` bank offline with `load_reference_dataset("parity")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional display name recorded on the generated dataset. |
| `accuracy` | `0.92` | Nominal strength of the individual detector or provider before fusion. In multiclass Gaussian generators this controls separation and is not a guarantee of observed top-1 accuracy. |
| `rep` | `2` | Number of independent detectors observing each latent Boolean condition. |
| `second_accuracy` | `null` | Nominal accuracy of detectors for the second XOR operand. Null uses the same accuracy as the first. Explicit values lie in [0.5, 1). |

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/gates.py) · [Scenario catalog](../scenarios.md)
