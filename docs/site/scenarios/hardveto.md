# hardveto

The positive label requires both presence and safety. Separate groups of detectors observe these two conditions.

Standard panel `standard-v6` · group `structured_rules` · `capability_probe`. Default bank has **6 providers** and **2 classes**. The suggested headline metric is `macro_f1`. Provider columns in order are `detect0`, `detect1`, `detect2`, `veto0`, `veto1`, `veto2`.

## What this tests

Test a rule that must reject a present but unsafe case even when the presence detectors agree.

Decisive case in this generator. A negative case with presence and failed safety.

## Oracle

Under default independent bits, multiply the detector-derived presence and safety posteriors. With a prevalence or decisive-case intervention, integrate over Boolean states under the reweighted prior.

Both `fit_oracle` and `test_oracle` contain probability arrays with one row per example and one column per class.

## Example draw

![Provider Brier scores and a diagnostic view for hardveto](figures/hardveto.png)

Default parameters, 4,096 generated rows per split, seed 1729. Left: empirical class-summed Brier loss for each provider on fit and test, plus the test loss of the untrained provider mean. Lower is better. Right: paired mean-fusion and oracle probabilities. The diagonal marks agreement. This is one draw for inspection.

```python
from fusionbench import generate_dataset

bank = generate_dataset("hardveto", n_per_split=4_096, seed=1729)
print(bank.meta["effective_parameters"])
```

Load the fixed `reference-v1` bank offline with `load_reference_dataset("hardveto")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional display name recorded on the generated dataset. |
| `positive_prevalence` | `null` | Target positive-class fraction in [0, 1]. Null preserves its natural prevalence. |
| `decisive_fraction` | `null` | Target fraction of decisive cases within the eligible label, in [0, 1]. Null preserves the natural conditional fraction. Settings assigning positive mass to impossible cases are rejected. |
| `acc_detect` | `0.85` | Nominal accuracy of a presence detector. |
| `acc_veto` | `0.88` | Nominal accuracy of a safety detector. |
| `rep` | `3` | Number of independent detectors observing each latent Boolean condition. |

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/gates.py) · [Scenario catalog](../scenarios.md)
