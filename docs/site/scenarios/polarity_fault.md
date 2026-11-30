# When a confident sensor points the wrong way

One sensor occasionally reverses the direction of its evidence. Six others keep their direction but share some noise.

A very high score from the unstable sensor has two explanations. It might be strong positive evidence, or strong negative evidence that got flipped. More extreme scores cannot remove the second possibility.

## Try it

Change the flip rate while keeping the other sensors fixed. Inspect cases where the unstable sensor strongly disagrees with the rest.

```python
from fusionbench import generate_dataset

bank = generate_dataset("polarity_fault", n_per_split=4_096, seed=1729)
variant = generate_dataset("polarity_fault", n_per_split=4_096, seed=1729, fault_rate=0.0)

# First case in the modified dataset. Rows are models and columns are classes.
print(variant.test_preds[0].round(2))
print("Observed class:", variant.test_y[0])
```

## What happens on a sample of 4,096 cases?

![When a confident sensor points the wrong way. Provider scores and the scenario diagnostic.](figures/polarity_fault.png)

On the left, the dots and crosses show how well each model predicted the labels on the fitting and test examples. Lower scores are better (class-summed Brier loss). The dashed line gives the test score for the simple average of the models.

On the right, find the average model prediction on the horizontal axis. The vertical axis gives the positive probability from the known generation rule (the oracle). Above the diagonal, the average was too low. Darker cells contain more test cases.

The sample uses the default settings and seed 1729.

## How the generator works

One detector occasionally flips its evidence sign. The other six provide stable Gaussian evidence with a common noise component.

Use the sign-flip mixture likelihood for the faulty source plus the Gaussian discriminant for the stable block. The faulty source’s log evidence is bounded when flips can occur.

The generator records this reference probability for every class and example in `fit_oracle` and `test_oracle`. Use it to evaluate your fusion rule after fitting.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional name for this dataset. |
| `fault_rate` | `0.1` | Probability that the unstable provider reverses the sign of its evidence. |
| `correlation` | `0.65` | Pairwise noise correlation among the six stable providers. |

## Dataset reference

Scenario ID: `polarity_fault`. The default configuration has 7 models and 2 classes. The benchmark reports `brier` as its primary metric. The provider columns are `unstable`, `stable_1`, `stable_2`, `stable_3`, `stable_4`, `stable_5`, `stable_6`.

Standard panel `standard-v6` · group `error_dependence` · `operational_stress`.

Load the fixed `reference-v1` bank offline with `load_reference_dataset("polarity_fault")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/polarity.py) · [Scenario catalog](../scenarios.md)
