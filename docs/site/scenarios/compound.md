# compound

The label requires safety and at least one of a core or rescue condition. Detectors observe each of those three conditions separately.

Standard panel `standard-v6` · group `structured_rules` · `capability_probe`. Default bank has **9 providers** and **2 classes**. The suggested headline metric is `macro_f1`. Provider columns in order are `core0`, `core1`, `core2`, `rescue0`, `rescue1`, `rescue2`, `safe0`, `safe1`, …, `safe2`.

## What this tests

Test whether a method can express a rescue inside a veto instead of treating the three groups as interchangeable votes.

Decisive case in this generator. A positive case with rescue and safety but without the core condition.

## Oracle

Under the default independent-bit prior, multiply the safety posterior by the noisy OR of core and rescue. Prevalence interventions reweight the Boolean patterns before posterior inference.

Both `fit_oracle` and `test_oracle` contain probability arrays with one row per example and one column per class.

## Example draw

![Provider Brier scores and a diagnostic view for compound](figures/compound.png)

Default parameters, 4,096 generated rows per split, seed 1729. Left: empirical class-summed Brier loss for each provider on fit and test, plus the test loss of the untrained provider mean. Lower is better. Right: paired mean-fusion and oracle probabilities. The diagonal marks agreement. This is one draw for inspection.

```python
from fusionbench import generate_dataset

bank = generate_dataset("compound", n_per_split=4_096, seed=1729)
print(bank.meta["effective_parameters"])
```

Load the fixed `reference-v1` bank offline with `load_reference_dataset("compound")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional display name recorded on the generated dataset. |
| `positive_prevalence` | `null` | Target positive-class fraction in [0, 1]. Null preserves its natural prevalence. |
| `decisive_fraction` | `null` | Target fraction of decisive cases within the eligible label, in [0, 1]. Null preserves the natural conditional fraction. Settings assigning positive mass to impossible cases are rejected. |
| `acc_core` | `0.78` | Nominal accuracy of the core-condition detectors. |
| `acc_rescue` | `0.9` | Nominal accuracy of the rescue-condition detectors. |
| `acc_safe` | `0.9` | Nominal accuracy of the safety-condition detectors. |
| `rep` | `3` | Number of independent detectors observing each latent Boolean condition. |

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/gates.py) · [Scenario catalog](../scenarios.md)
