# calibrated_suppressor

Two calibrated Gaussian providers have unequal signal strength. At high correlation the weaker one can help subtract noise from the stronger one.

Standard panel `standard-v6` · group `error_dependence` · `capability_probe`, `operational_stress`. Default bank has **2 providers** and **2 classes**. The suggested headline metric is `brier`. Provider columns in order are `source_0`, `source_1`.

## What this tests

Compare zero correlation with 0.85 to test whether the fusion family can exploit a negative joint coefficient even when both providers are individually informative.

## Oracle

Apply the joint Gaussian likelihood ratio with covariance-adjusted coefficients, including a negative coefficient when the suppression condition holds.

Both `fit_oracle` and `test_oracle` contain probability arrays with one row per example and one column per class.

## Example draw

![Provider Brier scores and a diagnostic view for calibrated_suppressor](figures/calibrated_suppressor.png)

Default parameters, 4,096 generated rows per split, seed 1729. Left: empirical class-summed Brier loss for each provider on fit and test, plus the test loss of the untrained provider mean. Lower is better. Right: paired mean-fusion and oracle probabilities. The diagonal marks agreement. This is one draw for inspection.

```python
from fusionbench import generate_dataset

bank = generate_dataset("calibrated_suppressor", n_per_split=4_096, seed=1729)
print(bank.meta["effective_parameters"])
```

Load the fixed `reference-v1` bank offline with `load_reference_dataset("calibrated_suppressor")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional display name recorded on the generated dataset. |
| `corr` | `0.85` | Correlation of Gaussian noise conditional on the label. Zero removes the shared noise in the block. |

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/correlated.py) · [Scenario catalog](../scenarios.md)
