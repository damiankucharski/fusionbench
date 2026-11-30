# deadweight

A block of calibrated detectors observes the binary label. The rest report independent random scores concentrated near 0.5.

Standard panel `standard-v6` · group `pool_selection` · `operational_stress`. Default bank has **10 providers** and **2 classes**. The suggested headline metric is `macro_f1`. Provider columns in order are `good0`, `good1`, `good2`, `good3`, `bad0`, `bad1`, `bad2`, `bad3`, …, `bad5`.

## What this tests

Measure whether a method can discard irrelevant providers without discarding useful evidence. Keep the good block fixed while growing the bad block.

## Oracle

Sum the log odds of the informative providers only. The ignored reports contribute a likelihood ratio of one.

Both `fit_oracle` and `test_oracle` contain probability arrays with one row per example and one column per class.

## Example draw

![Provider Brier scores and a diagnostic view for deadweight](figures/deadweight.png)

Default parameters, 4,096 generated rows per split, seed 1729. Left: empirical class-summed Brier loss for each provider on fit and test, plus the test loss of the untrained provider mean. Lower is better. Right: paired mean-fusion and oracle probabilities. The diagonal marks agreement. This is one draw for inspection.

```python
from fusionbench import generate_dataset

bank = generate_dataset("deadweight", n_per_split=4_096, seed=1729)
print(bank.meta["effective_parameters"])
```

Load the fixed `reference-v1` bank offline with `load_reference_dataset("deadweight")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional display name recorded on the generated dataset. |
| `n_good` | `4` | Number of label-informative providers. |
| `n_bad` | `6` | Number of label-independent providers near 0.5. |
| `accuracy` | `0.82` | Nominal strength of the individual detector or provider before fusion. In multiclass Gaussian generators this controls separation and is not a guarantee of observed top-1 accuracy. |

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/committee.py) · [Scenario catalog](../scenarios.md)
