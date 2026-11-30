# A shortcut that changes between environments

One model is equally reliable everywhere. A second one tends to agree with the label in one environment, guesses in another, and tends to give the opposite answer in a third.

The default fit set draws 80% of its cases from the aligned environment. The test set draws 80% from the reversed one. A method can learn the shortcut accurately on fit and still suffer on test.

## Try it

First use identical environment proportions on both splits. Then change only the test mixture to measure the effect of the shift.

```python
from fusionbench import generate_dataset

bank = generate_dataset("environment_shortcut", n_per_split=4_096, seed=1729)
variant = generate_dataset("environment_shortcut", n_per_split=4_096, seed=1729, test_mix=[0.8, 0.1, 0.1])

# First case in the modified dataset. Rows are models and columns are classes.
print(variant.test_preds[0].round(2))
print("Observed class:", variant.test_y[0])
```

## What happens on a sample of 4,096 cases?

![A shortcut that changes between environments. Provider scores and the scenario diagnostic.](figures/environment_shortcut.png)

On the left, the dots and crosses show how well each model predicted the labels on the fitting and test examples. Lower scores are better (class-summed Brier loss). The dashed line gives the test score for the simple average of the models.

On the right, find the average model prediction on the horizontal axis. The vertical axis gives the positive probability from the known generation rule (the oracle). Above the diagonal, the average was too low. Darker cells contain more test cases.

The sample uses the default settings and seed 1729.

## How the generator works

A stable vote and a shortcut vote predict the binary label. The shortcut can align with, ignore or oppose the label in three environments. Fit and test mix those environments differently.

Condition on the two reports and average over the current split’s environment mixture. The target mixture is known to the generator.

The generator records this reference probability for every class and example in `fit_oracle` and `test_oracle`. Use it to evaluate your fusion rule after fitting.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional name for this dataset. |
| `fit_mix` | `[0.8, 0.1, 0.1]` | Fit mixture weights for aligned, random and reversed shortcut environments, in that order. Supply three probabilities that sum to one. |
| `test_mix` | `[0.1, 0.1, 0.8]` | Test mixture weights for the same three environments. |
| `stable_accuracy` | `0.75` | Stable provider accuracy in every environment, in [0.5, 1]. |
| `shortcut_accuracy` | `0.9` | Shortcut accuracy in the aligned environment, in [0.5, 1]. Reversed accuracy is one minus this value. |
| `stable_only` | `false` | Replace shortcut reports with 0.5 while retaining the same provider axes. |

## Dataset reference

Scenario ID: `environment_shortcut`. The default configuration has 2 models and 2 classes. The benchmark reports `brier` as its primary metric. The provider columns are `stable`, `shortcut`.

Standard panel `standard-v6` · group `transfer_shift` · `operational_stress`.

Load the fixed `reference-v3` bank offline with `load_reference_dataset("environment_shortcut")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/environment_shortcut.py) · [Scenario catalog](../scenarios.md)
