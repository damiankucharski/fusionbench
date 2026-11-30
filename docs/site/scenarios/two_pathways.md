# two_pathways

Four latent conditions form two disjoint routes. The label is positive if A and B hold, or if C and D hold.

Standard panel `standard-v6` · group `structured_rules` · `capability_probe`. Default bank has **12 providers** and **2 classes**. The suggested headline metric is `macro_f1`. Provider columns in order are `a_d0`, `a_d1`, `a_d2`, `b_d0`, `b_d1`, `b_d2`, `c_d0`, `c_d1`, …, `d_d2`.

## What this tests

Test whether fusion discovers two alternative paths and tolerates cases where only one path can explain the label.

Decisive case in this generator. A positive case where only the second pathway is satisfied.

## Oracle

Under the default independent-bit prior, form one product per path and combine the path probabilities with noisy OR. With prevalence interventions, the oracle sums detector likelihoods over the reweighted Boolean states.

Both `fit_oracle` and `test_oracle` contain probability arrays with one row per example and one column per class.

## Example draw

![Provider Brier scores and a diagnostic view for two_pathways](figures/two_pathways.png)

Default parameters, 4,096 generated rows per split, seed 1729. Left: empirical class-summed Brier loss for each provider on fit and test, plus the test loss of the untrained provider mean. Lower is better. Right: paired mean-fusion and oracle probabilities. The diagonal marks agreement. This is one draw for inspection.

```python
from fusionbench import generate_dataset

bank = generate_dataset("two_pathways", n_per_split=4_096, seed=1729)
print(bank.meta["effective_parameters"])
```

Load the fixed `reference-v1` bank offline with `load_reference_dataset("two_pathways")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional display name recorded on the generated dataset. |
| `positive_prevalence` | `null` | Target positive-class fraction in [0, 1]. Null preserves its natural prevalence. |
| `decisive_fraction` | `null` | Target fraction of decisive cases within the eligible label, in [0, 1]. Null preserves the natural conditional fraction. Settings assigning positive mass to impossible cases are rejected. |
| `accuracy` | `0.9` | Nominal strength of the individual detector or provider before fusion. In multiclass Gaussian generators this controls separation and is not a guarantee of observed top-1 accuracy. |
| `rep` | `3` | Number of independent detectors observing each latent Boolean condition. |

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/gates.py) · [Scenario catalog](../scenarios.md)
