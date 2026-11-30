# When eight opinions repeat the same error

Eight models share a source of error. Two others get independent observations. All ten can have the same individual accuracy, but their votes carry different amounts of new information.

If eight models favor a positive label and the other two favor a negative label, a vote count looks decisive. The interpretation changes if those eight are nearly copies of one another. The two independent observations deserve more attention than their number suggests.

## Try it

Increase the correlation within the group of eight while holding each model’s accuracy fixed. This isolates the cost of counting shared evidence several times.

```python
from fusionbench import generate_dataset

bank = generate_dataset("correlated", n_per_split=4_096, seed=1729)
variant = generate_dataset("correlated", n_per_split=4_096, seed=1729, corr=0.0)

# First case in the modified dataset. Rows are models and columns are classes.
print(variant.test_preds[0].round(2))
print("Observed class:", variant.test_y[0])
```

## What happens on a sample of 4,096 cases?

![When eight opinions repeat the same error. Provider scores and the scenario diagnostic.](figures/correlated.png)

On the left, the dots and crosses show how well each model predicted the labels on the fitting and test examples. Lower scores are better (class-summed Brier loss). The dashed line gives the test score for the simple average of the models.

On the right, find the average model prediction on the horizontal axis. The vertical axis gives the positive probability from the known generation rule (the oracle). Above the diagonal, the average was too low. Darker cells contain more test cases.

The sample uses the default settings and seed 1729.

## How the generator works

One block shares Gaussian noise conditional on the label. Outside that block, reports retain the same marginal accuracy and have independent noise.

A binary Gaussian discriminant uses the inverse covariance to discount repeated evidence.

The generator records this reference probability for every class and example in `fit_oracle` and `test_oracle`. Use it to evaluate your fusion rule after fitting.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional name for this dataset. |
| `n_block` | `8` | Number of providers in the correlated block. |
| `n_diverse` | `2` | Number of independent providers outside that block. |
| `accuracy` | `0.75` | Probability that an individual detector correctly identifies the binary condition it observes. Finite samples will vary. |
| `corr` | `0.85` | Correlation of Gaussian noise conditional on the label. Zero removes the shared noise in the block. |

## Dataset reference

Scenario ID: `correlated`. The default configuration has 10 models and 2 classes. The benchmark reports `macro_f1` as its primary metric. The provider columns are `block0`, `block1`, `block2`, `block3`, `block4`, `block5`, `block6`, `block7`, …, `diverse1`.

Standard panel `standard-v6` · group `error_dependence` · `operational_stress`.

Load the fixed `reference-v1` bank offline with `load_reference_dataset("correlated")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/correlated.py) · [Scenario catalog](../scenarios.md)
