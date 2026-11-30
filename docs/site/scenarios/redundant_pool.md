# redundant_pool

An informative anchor is joined by anonymous candidates. The null candidates add no conditional label information. The positive control introduces one informed candidate.

Standard panel `standard-v6` · group `pool_selection` · `operational_stress`, `reference`. Default bank has **16 providers** and **2 classes**. The suggested headline metric is `brier`. Provider columns in order are `model_0`, `model_1`, `model_2`, `model_3`, `model_4`, `model_5`, `model_6`, `model_7`, …, `model_15`.

## What this tests

Measure how often a wide search selects apparent improvements caused by fit noise. Pair the null with the positive control to check whether selection still detects real signal.

## Oracle

Return the anchor posterior in the null arm. In the positive arm, return the informed candidate’s report, which already incorporates the anchor posterior and the extra vote likelihood.

Both `fit_oracle` and `test_oracle` contain probability arrays with one row per example and one column per class.

## Example draw

![Provider Brier scores and a diagnostic view for redundant_pool](figures/redundant_pool.png)

Default parameters, 4,096 generated rows per split, seed 1729. Left: empirical class-summed Brier loss for each provider on fit and test, plus the test loss of the untrained provider mean. Lower is better. Right: paired mean-fusion and oracle probabilities. The diagonal marks agreement. This is one draw for inspection.

```python
from fusionbench import generate_dataset

bank = generate_dataset("redundant_pool", n_per_split=4_096, seed=1729)
print(bank.meta["effective_parameters"])
```

Load the fixed `reference-v3` bank offline with `load_reference_dataset("redundant_pool")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional display name recorded on the generated dataset. |
| `n_candidates` | `15` | Number of anonymous candidates in addition to the anchor. Zero is valid for the null arm. |
| `positive_control` | `false` | Enable one candidate with genuine label information. Requires at least one candidate. |
| `candidate_accuracy` | `0.8` | Accuracy of the informed candidate when the positive control is enabled, in [0.5, 1]. |
| `role_seed` | `0` | Nonnegative RNG seed for assigning anonymous provider slots to roles. Independent of the sampling seed. |

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/redundant_pool.py) · [Scenario catalog](../scenarios.md)
