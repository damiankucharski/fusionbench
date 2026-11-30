# miscalibration

Providers first report calibrated binary evidence. Distinct positive multipliers then stretch or shrink their log odds, preserving class decisions.

Standard panel `standard-v6` · group `evidence_calibration` · `operational_stress`. Default bank has **6 providers** and **2 classes**. The suggested headline metric is `log_loss`. Provider columns in order are `m0`, `m1`, `m2`, `m3`, `m4`, `m5`.

## What this tests

Use log loss to detect distortions that individual accuracy misses. Set temperature_range to zero for the calibrated control.

## Oracle

Undo each multiplier and accumulate detector likelihood ratios. The historical endpoint at temperature_range = 1 retains its original clipping behavior for reproducibility.

Both `fit_oracle` and `test_oracle` contain probability arrays with one row per example and one column per class.

## Example draw

![Provider Brier scores and a diagnostic view for miscalibration](figures/miscalibration.png)

Default parameters, 4,096 generated rows per split, seed 1729. Left: empirical class-summed Brier loss for each provider on fit and test, plus the test loss of the untrained provider mean. Lower is better. Right: reliability of the weakest and strongest logit multipliers in ten equal-width probability bins. Empty bins are omitted. This is one draw for inspection.

```python
from fusionbench import generate_dataset

bank = generate_dataset("miscalibration", n_per_split=4_096, seed=1729)
print(bank.meta["effective_parameters"])
```

Load the fixed `reference-v1` bank offline with `load_reference_dataset("miscalibration")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional display name recorded on the generated dataset. |
| `k` | `6` | Number of providers (positive integer). |
| `accuracy` | `0.78` | Nominal strength of the individual detector or provider before fusion. In multiclass Gaussian generators this controls separation and is not a guarantee of observed top-1 accuracy. |
| `temperature_range` | `1.0` | Exponent in [0, 1] applied to the evenly spaced logit multipliers from 0.5 to 2.5. Zero makes all multipliers one. |

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/calibration.py) · [Scenario catalog](../scenarios.md)
