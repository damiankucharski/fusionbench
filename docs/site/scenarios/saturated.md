# saturated

High-strength multiclass predictors share most of their Gaussian logit noise. Additional columns often repeat the first provider’s evidence.

Standard panel `standard-v6` · group `error_dependence` · `operational_stress`. Default bank has **6 providers** and **4 classes**. The suggested headline metric is `macro_f1`. Provider columns in order are `m0`, `m1`, `m2`, `m3`, `m4`, `m5`.

## What this tests

Check how much fusion helps when individual performance is already high. Report improvement over one provider alongside inference cost.

## Oracle

The Gaussian class posterior rescales the pooled log evidence to account for the common noise.

Both `fit_oracle` and `test_oracle` contain probability arrays with one row per example and one column per class.

## Example draw

![Provider Brier scores and a diagnostic view for saturated](figures/saturated.png)

Default parameters, 4,096 generated rows per split, seed 1729. Left: empirical class-summed Brier loss for each provider on fit and test, plus the test loss of the untrained provider mean. Lower is better. Right: test confusion matrix for the provider mean, normalized within each true class. This is one draw for inspection.

```python
from fusionbench import generate_dataset

bank = generate_dataset("saturated", n_per_split=4_096, seed=1729)
print(bank.meta["effective_parameters"])
```

Load the fixed `reference-v1` bank offline with `load_reference_dataset("saturated")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional display name recorded on the generated dataset. |
| `k` | `6` | Number of providers (positive integer). |
| `n_classes` | `4` | Number of class columns (positive integer, at least two, with a minimum of three for the provider panels). |
| `accuracy` | `0.95` | Nominal strength of the individual detector or provider before fusion. In multiclass Gaussian generators this controls separation and is not a guarantee of observed top-1 accuracy. |
| `corr` | `0.95` | Correlation of Gaussian noise conditional on the label. Zero removes the shared noise in the block. |

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/committee.py) · [Scenario catalog](../scenarios.md)
