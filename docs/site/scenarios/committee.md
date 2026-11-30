# committee

Draw a uniform binary label, then generate independent Gaussian evidence for it. Each provider reports its calibrated positive probability.

Standard panel `standard-v6` · group `evidence_calibration` · `capability_probe`, `reference`. Default bank has **10 providers** and **2 classes**. The suggested headline metric is `macro_f1`. Provider columns in order are `m0`, `m1`, `m2`, `m3`, `m4`, `m5`, `m6`, `m7`, …, `m9`.

## What this tests

Establish how fusion accumulates complementary evidence when every provider is useful. Vary pool size and detector strength independently.

## Oracle

Sum the providers’ log odds and apply the logistic function. The balanced prior contributes zero log odds.

Both `fit_oracle` and `test_oracle` contain probability arrays with one row per example and one column per class.

## Example draw

![Provider Brier scores and a diagnostic view for committee](figures/committee.png)

Default parameters, 4,096 generated rows per split, seed 1729. Left: empirical class-summed Brier loss for each provider on fit and test, plus the test loss of the untrained provider mean. Lower is better. Right: paired mean-fusion and oracle probabilities. The diagonal marks agreement. This is one draw for inspection.

```python
from fusionbench import generate_dataset

bank = generate_dataset("committee", n_per_split=4_096, seed=1729)
print(bank.meta["effective_parameters"])
```

Load the fixed `reference-v1` bank offline with `load_reference_dataset("committee")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional display name recorded on the generated dataset. |
| `k` | `10` | Number of providers (positive integer). |
| `accuracy` | `0.75` | Nominal strength of the individual detector or provider before fusion. In multiclass Gaussian generators this controls separation and is not a guarantee of observed top-1 accuracy. |

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/committee.py) · [Scenario catalog](../scenarios.md)
