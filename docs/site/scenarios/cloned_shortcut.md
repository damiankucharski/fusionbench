# Six votes can come from one shortcut

Two models provide stable evidence. Six others follow a shortcut. On a cloned row all six shortcut models repeat one vote, and at deployment their votes can reverse together.

At the default settings a six-to-two majority can reflect a single shared observation. A method that trusts the majority during fitting is especially exposed when the shortcut changes direction.

## Try it

Vary cloning and test reversal independently. Turning off reversal tests the effect of repeated evidence even when the shortcut keeps its direction.

```python
from fusionbench import generate_dataset

bank = generate_dataset("cloned_shortcut", n_per_split=4_096, seed=1729)
variant = generate_dataset("cloned_shortcut", n_per_split=4_096, seed=1729, test_reversal_probability=0.0)

# First case in the modified dataset. Rows are models and columns are classes.
print(variant.test_preds[0].round(2))
print("Observed class:", variant.test_y[0])
```

## What happens on a sample of 4,096 cases?

![Six votes can come from one shortcut. Provider scores and the scenario diagnostic.](figures/cloned_shortcut.png)

On the left, the dots and crosses show how well each model predicted the labels on the fitting and test examples. Lower scores are better (class-summed Brier loss). The dashed line gives the test score for the simple average of the models.

On the right, find the average model prediction on the horizontal axis. The vertical axis gives the positive probability from the known generation rule (the oracle). Above the diagonal, the average was too low. Darker cells contain more test cases.

The sample uses the default settings and seed 1729.

## How the generator works

Two stable reports compete with six shortcut reports that can share a common vote. At test time the common shortcut can reverse.

Use split-specific likelihoods for the stable and joint shortcut votes. Treat repeated votes as dependent observations.

The generator records this reference probability for every class and example in `fit_oracle` and `test_oracle`. Use it to evaluate your fusion rule after fitting.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional name for this dataset. |
| `clone_probability` | `1.0` | Probability in [0, 1] that a shortcut provider reports the common shortcut vote. |
| `test_reversal_probability` | `1.0` | Probability in [0, 1] of reversing the common shortcut at test time. |

## Dataset reference

Scenario ID: `cloned_shortcut`. The default configuration has 8 models and 2 classes. The benchmark reports `brier` as its primary metric. The provider columns are `stable_0`, `stable_1`, `shortcut_0`, `shortcut_1`, `shortcut_2`, `shortcut_3`, `shortcut_4`, `shortcut_5`.

Standard panel `standard-v6` · group `transfer_shift` · `operational_stress`.

Load the fixed `reference-v4` bank offline with `load_reference_dataset("cloned_shortcut")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/cloned_shortcut.py) · [Scenario catalog](../scenarios.md)
