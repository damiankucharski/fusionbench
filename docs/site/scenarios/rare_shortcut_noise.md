# rare_shortcut_noise

A generalist, regional specialist, region cue and shortcut report votes. The split settings independently change regional prevalence, shortcut activity, provider sign flips and observed-label noise.

Standard panel `standard-v6` · group `transfer_shift` · `operational_stress`. Default bank has **4 providers** and **2 classes**. The suggested headline metric is `brier`. Provider columns in order are `generalist`, `specialist`, `routing_cue`, `shortcut`.

## What this tests

Vary one axis first, then combine shifts to measure how a fusion rule handles sparse evidence for a legitimate region and a strong but transient shortcut.

## Oracle

Enumerate all 16 vote patterns, compute clean-label likelihoods and integrate the configured label flip to obtain the observed-label posterior for each split.

Both `fit_oracle` and `test_oracle` contain probability arrays with one row per example and one column per class.

## Example draw

![Provider Brier scores and a diagnostic view for rare_shortcut_noise](figures/rare_shortcut_noise.png)

Default parameters, 4,096 generated rows per split, seed 1729. Left: empirical class-summed Brier loss for each provider on fit and test, plus the test loss of the untrained provider mean. Lower is better. Right: paired mean-fusion and oracle probabilities. The diagonal marks agreement. This is one draw for inspection.

```python
from fusionbench import generate_dataset

bank = generate_dataset("rare_shortcut_noise", n_per_split=4_096, seed=1729)
print(bank.meta["effective_parameters"])
```

Load the fixed `reference-v5` bank offline with `load_reference_dataset("rare_shortcut_noise")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional display name recorded on the generated dataset. |
| `region_fit` | `0.05` | Fraction of fit rows in the specialist region. |
| `region_test` | `0.5` | Fraction of test rows in the specialist region. |
| `shortcut_fit` | `1.0` | Fit fraction with an active shortcut. Inactive votes are random. |
| `shortcut_test` | `0.0` | Test fraction with an active shortcut. |
| `provider_noise_fit` | `0.0` | Fit probability of independently flipping each of the generalist and specialist votes. |
| `provider_noise_test` | `0.2` | Test probability of the same vote flips. |
| `label_noise_fit` | `0.0` | Fit probability of flipping the observed label after drawing votes from the clean label. |
| `label_noise_test` | `0.0` | Test probability of the same label flip. |

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/rare_shortcut_noise.py) · [Scenario catalog](../scenarios.md)
