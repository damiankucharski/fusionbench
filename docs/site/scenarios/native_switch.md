# native_switch

Two anonymous operands and four distractors form six provider columns. At the default label law, the operand farther from 27/64 sets the probability of a positive label.

Standard panel `standard-v6` · group `structured_rules` · `capability_probe`. Default bank has **6 providers** and **2 classes**. The suggested headline metric is `brier`. Provider columns in order are `p0`, `p1`, `p2`, `p3`, `p4`, `p5`.

## What this tests

Diagnose whether a method can find a confidence switch and the two relevant inputs. The additive-logit endpoint provides a control on the same feature distribution.

## Oracle

Take the farther operand, breaking ties in favor of A, and interpolate with the additive-logit control using mixing. The control is sigmoid(0.2 + 0.7 × logit(A) + 0.7 × logit(B)).

Both `fit_oracle` and `test_oracle` contain probability arrays with one row per example and one column per class.

## Example draw

![Provider Brier scores and a diagnostic view for native_switch](figures/native_switch.png)

Default parameters, 4,096 generated rows per split, seed 1729. Left: empirical class-summed Brier loss for each provider on fit and test, plus the test loss of the untrained provider mean. Lower is better. Right: conditional label law over operand probabilities. This grid illustrates the rule, including scores outside the sampled support. This is one draw for inspection.

```python
from fusionbench import generate_dataset

bank = generate_dataset("native_switch", n_per_split=4_096, seed=1729)
print(bank.meta["effective_parameters"])
```

Load the fixed `reference-v1` bank offline with `load_reference_dataset("native_switch")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional display name recorded on the generated dataset. |
| `mixing` | `0.0` | Weight in [0, 1] of the additive-logit control in the label probability. Zero gives the native switch. |
| `role_seed` | `0` | Nonnegative RNG seed for assigning anonymous provider slots to roles. Independent of the sampling seed. |
| `material_fraction` | `null` | Target fraction in [0, 1] of rows where the two operands differ by at least 0.25. Null retains the original grid sampling. |

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/native_switch.py) · [Scenario catalog](../scenarios.md)
