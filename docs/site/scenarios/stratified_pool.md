# stratified_pool

Eight symmetric providers report one of two evidence strengths. Fit and test both stratify by strength and observed label. Provider 0 can contribute extra signal beyond the mean.

Standard panel `standard-v6` · group `pool_selection` · `operational_stress`, `reference`. Default bank has **8 providers** and **2 classes**. The suggested headline metric is `brier`. Provider columns in order are `provider_0`, `provider_1`, `provider_2`, `provider_3`, `provider_4`, `provider_5`, `provider_6`, `provider_7`.

## What this tests

Isolate fit selection noise in matched strata. Set specialization to zero for an exact mean control or increase the fit sample count at fixed specialization.

## Oracle

Interpolate the mean of all eight reports with provider 0 using specialization. The generator exposes the full finite support.

Both `fit_oracle` and `test_oracle` contain probability arrays with one row per example and one column per class.

## Example draw

![Provider Brier scores and a diagnostic view for stratified_pool](figures/stratified_pool.png)

Default parameters, 4,096 generated rows per split, seed 1729. Left: empirical class-summed Brier loss for each provider on fit and test, plus the test loss of the untrained provider mean. Lower is better. Right: paired mean-fusion and oracle probabilities. The diagonal marks agreement. This is one draw for inspection.

```python
from fusionbench import generate_dataset

bank = generate_dataset("stratified_pool", n_per_split=4_096, seed=1729)
print(bank.meta["effective_parameters"])
```

Load the fixed `reference-v5` bank offline with `load_reference_dataset("stratified_pool")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional display name recorded on the generated dataset. |
| `specialization` | `0.25` | Mixture weight in [0, 1] on provider 0. The remainder goes to the provider mean. |

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/stratified_pool.py) · [Scenario catalog](../scenarios.md)
