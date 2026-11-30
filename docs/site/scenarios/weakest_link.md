# weakest_link

Every latent condition must hold for a positive label. Each has its own group of detectors.

Standard panel `standard-v6` · group `structured_rules` · `capability_probe`. Default bank has **8 providers** and **2 classes**. The suggested headline metric is `macro_f1`. Provider columns in order are `link0_d0`, `link0_d1`, `link1_d0`, `link1_d1`, `link2_d0`, `link2_d1`, `link3_d0`, `link3_d1`.

## What this tests

Test conjunctions of increasing depth and cases in which one failed condition must override many supported ones.

Decisive case in this generator. A negative case with exactly one failed condition.

## Oracle

Under default independent bits, multiply the condition posteriors. With a prevalence or decisive-case intervention, integrate the conjunction under the reweighted latent count distribution.

Both `fit_oracle` and `test_oracle` contain probability arrays with one row per example and one column per class.

## Example draw

![Provider Brier scores and a diagnostic view for weakest_link](figures/weakest_link.png)

Default parameters, 4,096 generated rows per split, seed 1729. Left: empirical class-summed Brier loss for each provider on fit and test, plus the test loss of the untrained provider mean. Lower is better. Right: paired mean-fusion and oracle probabilities. The diagonal marks agreement. This is one draw for inspection.

```python
from fusionbench import generate_dataset

bank = generate_dataset("weakest_link", n_per_split=4_096, seed=1729)
print(bank.meta["effective_parameters"])
```

Load the fixed `reference-v1` bank offline with `load_reference_dataset("weakest_link")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional display name recorded on the generated dataset. |
| `positive_prevalence` | `null` | Target positive-class fraction in [0, 1]. Null preserves its natural prevalence. |
| `decisive_fraction` | `null` | Target fraction of decisive cases within the eligible label, in [0, 1]. Null preserves the natural conditional fraction. Settings assigning positive mass to impossible cases are rejected. |
| `m` | `4` | Number of required conditions in the conjunction. |
| `accuracy` | `0.85` | Nominal strength of the individual detector or provider before fusion. In multiclass Gaussian generators this controls separation and is not a guarantee of observed top-1 accuracy. |
| `rep` | `2` | Number of independent detectors observing each latent Boolean condition. |

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/gates.py) · [Scenario catalog](../scenarios.md)
