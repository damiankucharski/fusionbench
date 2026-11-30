# needle

The deadweight generator with a much wider pool. Under defaults only 3 of 100 providers observe the label.

Standard panel `standard-v6` · group `pool_selection` · `operational_stress`. Default bank has **100 providers** and **2 classes**. The suggested headline metric is `macro_f1`. Provider columns in order are `good0`, `good1`, `good2`, `bad0`, `bad1`, `bad2`, `bad3`, `bad4`, …, `bad96`.

## What this tests

Stress feature selection and overfitting under a large search space. Compare methods at matched fit sizes and report the size of the selected subset.

## Oracle

Sum the log odds of the three informative providers at defaults. The same rule applies when their number is changed.

Both `fit_oracle` and `test_oracle` contain probability arrays with one row per example and one column per class.

## Example draw

![Provider Brier scores and a diagnostic view for needle](figures/needle.png)

Default parameters, 4,096 generated rows per split, seed 1729. Left: empirical class-summed Brier loss for each provider on fit and test, plus the test loss of the untrained provider mean. Lower is better. Right: paired mean-fusion and oracle probabilities. The diagonal marks agreement. This is one draw for inspection.

```python
from fusionbench import generate_dataset

bank = generate_dataset("needle", n_per_split=4_096, seed=1729)
print(bank.meta["effective_parameters"])
```

Load the fixed `reference-v1` bank offline with `load_reference_dataset("needle")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional display name recorded on the generated dataset. |
| `n_good` | `3` | Number of label-informative providers. |
| `n_bad` | `97` | Number of label-independent providers near 0.5. |
| `accuracy` | `0.8` | Nominal strength of the individual detector or provider before fusion. In multiclass Gaussian generators this controls separation and is not a guarantee of observed top-1 accuracy. |

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/committee.py) · [Scenario catalog](../scenarios.md)
