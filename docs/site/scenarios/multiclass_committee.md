# multiclass_committee

Draw a uniform class label. Independent Gaussian logit vectors boost the correct class before the providers report normalized probabilities.

Standard panel `standard-v6` · group `evidence_calibration` · `capability_probe`, `reference`. Default bank has **8 providers** and **5 classes**. The suggested headline metric is `macro_f1`. Provider columns in order are `m0`, `m1`, `m2`, `m3`, `m4`, `m5`, `m6`, `m7`.

## What this tests

Use as a multiclass evidence-accumulation control before adding shared errors or class-specific confusions.

## Oracle

Combine the independent Gaussian logits via a strength-weighted product of reported class probabilities, normalized across the classes.

Both `fit_oracle` and `test_oracle` contain probability arrays with one row per example and one column per class.

## Example draw

![Provider Brier scores and a diagnostic view for multiclass_committee](figures/multiclass_committee.png)

Default parameters, 4,096 generated rows per split, seed 1729. Left: empirical class-summed Brier loss for each provider on fit and test, plus the test loss of the untrained provider mean. Lower is better. Right: test confusion matrix for the provider mean, normalized within each true class. This is one draw for inspection.

```python
from fusionbench import generate_dataset

bank = generate_dataset("multiclass_committee", n_per_split=4_096, seed=1729)
print(bank.meta["effective_parameters"])
```

Load the fixed `reference-v1` bank offline with `load_reference_dataset("multiclass_committee")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional display name recorded on the generated dataset. |
| `k` | `8` | Number of providers (positive integer). |
| `n_classes` | `5` | Number of class columns (positive integer, at least two, with a minimum of three for the provider panels). |
| `accuracy` | `0.6` | Nominal strength of the individual detector or provider before fusion. In multiclass Gaussian generators this controls separation and is not a guarantee of observed top-1 accuracy. |

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/calibration.py) · [Scenario catalog](../scenarios.md)
