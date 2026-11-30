# compositional_switch

Four of six anonymous scores determine the default label probability through max(min(A, B), min(C, D)). The corner component produces cases where individual operands matter.

Standard panel `standard-v6` · group `structured_rules` · `capability_probe`. Default bank has **6 providers** and **2 classes**. The suggested headline metric is `brier`. Provider columns in order are `p0`, `p1`, `p2`, `p3`, `p4`, `p5`.

## What this tests

Test structural search for nested operators and compare with an additive-logit label law on coupled draws.

## Oracle

Evaluate the planted max/min expression at composition, or the configured additive-logit control at logit.

Both `fit_oracle` and `test_oracle` contain probability arrays with one row per example and one column per class.

## Example draw

![Provider Brier scores and a diagnostic view for compositional_switch](figures/compositional_switch.png)

Default parameters, 4,096 generated rows per split, seed 1729. Left: empirical class-summed Brier loss for each provider on fit and test, plus the test loss of the untrained provider mean. Lower is better. Right: each test row mapped to the minima of the two branches. The larger minimum sets the oracle probability. This is one draw for inspection.

```python
from fusionbench import generate_dataset

bank = generate_dataset("compositional_switch", n_per_split=4_096, seed=1729)
print(bank.meta["effective_parameters"])
```

Load the fixed `reference-v1` bank offline with `load_reference_dataset("compositional_switch")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional display name recorded on the generated dataset. |
| `law` | `"composition"` | Label probability rule, either `composition` or `logit`. The provider inputs can be held fixed. |
| `role_seed` | `0` | Nonnegative RNG seed for assigning anonymous provider slots to roles. Independent of the sampling seed. |
| `corner_probability` | `0.5` | Probability in [0, 1] of drawing from the informative corner component rather than the ordinary score component. |

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/compositional_switch.py) · [Scenario catalog](../scenarios.md)
