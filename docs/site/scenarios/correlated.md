# correlated

One block shares Gaussian noise conditional on the label. Outside that block, reports retain the same marginal accuracy and have independent noise.

Standard panel `standard-v6` · group `error_dependence` · `operational_stress`. Default bank has **10 providers** and **2 classes**. The suggested headline metric is `macro_f1`. Provider columns in order are `block0`, `block1`, `block2`, `block3`, `block4`, `block5`, `block6`, `block7`, …, `diverse1`.

## What this tests

Sweep correlation with fixed marginal accuracy to isolate dependence from quality. A large correlated block should have less influence than the same number of independent providers.

## Oracle

A binary Gaussian discriminant uses the inverse covariance to discount repeated evidence.

Both `fit_oracle` and `test_oracle` contain probability arrays with one row per example and one column per class.

## Example draw

![Provider Brier scores and a diagnostic view for correlated](figures/correlated.png)

Default parameters, 4,096 generated rows per split, seed 1729. Left: empirical class-summed Brier loss for each provider on fit and test, plus the test loss of the untrained provider mean. Lower is better. Right: paired mean-fusion and oracle probabilities. The diagonal marks agreement. This is one draw for inspection.

```python
from fusionbench import generate_dataset

bank = generate_dataset("correlated", n_per_split=4_096, seed=1729)
print(bank.meta["effective_parameters"])
```

Load the fixed `reference-v1` bank offline with `load_reference_dataset("correlated")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional display name recorded on the generated dataset. |
| `n_block` | `8` | Number of providers in the correlated block. |
| `n_diverse` | `2` | Number of independent providers outside that block. |
| `accuracy` | `0.75` | Nominal strength of the individual detector or provider before fusion. In multiclass Gaussian generators this controls separation and is not a guarantee of observed top-1 accuracy. |
| `corr` | `0.85` | Correlation of Gaussian noise conditional on the label. Zero removes the shared noise in the block. |

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/correlated.py) · [Scenario catalog](../scenarios.md)
