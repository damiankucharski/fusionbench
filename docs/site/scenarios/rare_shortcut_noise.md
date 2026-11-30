# When the useful exception grows and the shortcut fades

A specialist helps on a small set of cases, while another model reports a shortcut. Both can look predictive during fitting for quite different reasons.

With default settings the specialist region grows from 5% of fit examples to 50% of test examples. Meanwhile the shortcut goes from active on every fit row to inactive on every test row, and the generalist and specialist votes also get noisier.

## Try it

Start by matching all fit and test settings. Then change region frequency, shortcut activity, provider noise or label noise one at a time before combining them.

```python
from fusionbench import generate_dataset

bank = generate_dataset("rare_shortcut_noise", n_per_split=4_096, seed=1729)
variant = generate_dataset("rare_shortcut_noise", n_per_split=4_096, seed=1729, region_test=0.05, shortcut_test=1.0, provider_noise_test=0.0)

# First case in the modified dataset. Rows are models and columns are classes.
print(variant.test_preds[0].round(2))
print("Observed class:", variant.test_y[0])
```

## What happens on a sample of 4,096 cases?

![When the useful exception grows and the shortcut fades. Provider scores and the scenario diagnostic.](figures/rare_shortcut_noise.png)

On the left, the dots and crosses show how well each model predicted the labels on the fitting and test examples. Lower scores are better (class-summed Brier loss). The dashed line gives the test score for the simple average of the models.

On the right, find the average model prediction on the horizontal axis. The vertical axis gives the positive probability from the known generation rule (the oracle). Above the diagonal, the average was too low. Darker cells contain more test cases.

The sample uses the default settings and seed 1729.

## How the generator works

A generalist, regional specialist, region cue and shortcut report votes. The split settings independently change regional prevalence, shortcut activity, provider sign flips and observed-label noise.

Enumerate all 16 vote patterns, compute clean-label likelihoods and integrate the configured label flip to obtain the observed-label posterior for each split.

The generator records this reference probability for every class and example in `fit_oracle` and `test_oracle`. Use it to evaluate your fusion rule after fitting.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional name for this dataset. |
| `region_fit` | `0.05` | Fraction of fit rows in the specialist region. |
| `region_test` | `0.5` | Fraction of test rows in the specialist region. |
| `shortcut_fit` | `1.0` | Fit fraction with an active shortcut. Inactive votes are random. |
| `shortcut_test` | `0.0` | Test fraction with an active shortcut. |
| `provider_noise_fit` | `0.0` | Fit probability of independently flipping each of the generalist and specialist votes. |
| `provider_noise_test` | `0.2` | Test probability of the same vote flips. |
| `label_noise_fit` | `0.0` | Fit probability of flipping the observed label after drawing votes from the clean label. |
| `label_noise_test` | `0.0` | Test probability of the same label flip. |

## Dataset reference

Scenario ID: `rare_shortcut_noise`. The default configuration has 4 models and 2 classes. The benchmark reports `brier` as its primary metric. The provider columns are `generalist`, `specialist`, `routing_cue`, `shortcut`.

Standard panel `standard-v6` · group `transfer_shift` · `operational_stress`.

Load the fixed `reference-v5` bank offline with `load_reference_dataset("rare_shortcut_noise")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/rare_shortcut_noise.py) · [Scenario catalog](../scenarios.md)
