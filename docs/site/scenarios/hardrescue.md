# hardrescue

Any one of several latent conditions can trigger the positive label. Each condition has its own replicated detectors.

Standard panel `standard-v6` · group `structured_rules` · `capability_probe`. Default bank has **6 providers** and **2 classes**. The suggested headline metric is `macro_f1`. Provider columns in order are `c0_d0`, `c0_d1`, `c1_d0`, `c1_d1`, `c2_d0`, `c2_d1`.

## What this tests

Measure the ability to retain a single supported positive condition when other conditions appear absent.

Decisive case in this generator. A positive case with exactly one active condition.

## Oracle

Under default independent bits, subtract the product of all absence probabilities from one. With a prevalence or decisive-case intervention, integrate the OR label over the reweighted latent count distribution.

Both `fit_oracle` and `test_oracle` contain probability arrays with one row per example and one column per class.

## Example draw

![Provider Brier scores and a diagnostic view for hardrescue](figures/hardrescue.png)

Default parameters, 4,096 generated rows per split, seed 1729. Left: empirical class-summed Brier loss for each provider on fit and test, plus the test loss of the untrained provider mean. Lower is better. Right: paired mean-fusion and oracle probabilities. The diagonal marks agreement. This is one draw for inspection.

```python
from fusionbench import generate_dataset

bank = generate_dataset("hardrescue", n_per_split=4_096, seed=1729)
print(bank.meta["effective_parameters"])
```

Load the fixed `reference-v1` bank offline with `load_reference_dataset("hardrescue")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional display name recorded on the generated dataset. |
| `positive_prevalence` | `null` | Target positive-class fraction in [0, 1]. Null preserves its natural prevalence. |
| `decisive_fraction` | `null` | Target fraction of decisive cases within the eligible label, in [0, 1]. Null preserves the natural conditional fraction. Settings assigning positive mass to impossible cases are rejected. |
| `n_detect` | `3` | Number of alternative conditions that can trigger a positive label. |
| `accuracy` | `0.88` | Nominal strength of the individual detector or provider before fusion. In multiclass Gaussian generators this controls separation and is not a guarantee of observed top-1 accuracy. |
| `rep` | `2` | Number of independent detectors observing each latent Boolean condition. |

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/gates.py) · [Scenario catalog](../scenarios.md)
