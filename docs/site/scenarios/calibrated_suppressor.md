# Why a useful model can deserve a negative weight

Two models both predict the label better than chance. One has a stronger signal, but the same disturbance moves both scores. Can the weaker model help you correct the stronger one?

When both readings rise together, part of the rise can come from their shared noise. A rise in the strong reading alone tells a different story. In this generator the best joint rule can subtract some of the weaker reading even though that reading is useful on its own.

## Try it

Compare independent readings with strongly correlated ones. A method restricted to positive weights can lose information in the second setting.

```python
from fusionbench import generate_dataset

bank = generate_dataset("calibrated_suppressor", n_per_split=4_096, seed=1729)
variant = generate_dataset("calibrated_suppressor", n_per_split=4_096, seed=1729, corr=0.0)

# First case in the modified dataset. Rows are models and columns are classes.
print(variant.test_preds[0].round(2))
print("Observed class:", variant.test_y[0])
```

## What happens on a sample of 4,096 cases?

![Why a useful model can deserve a negative weight. Provider scores and the scenario diagnostic.](figures/calibrated_suppressor.png)

On the left, the dots and crosses show how well each model predicted the labels on the fitting and test examples. Lower scores are better (class-summed Brier loss). The dashed line gives the test score for the simple average of the models.

On the right, find the average model prediction on the horizontal axis. The vertical axis gives the positive probability from the known generation rule (the oracle). Above the diagonal, the average was too low. Darker cells contain more test cases.

The sample uses the default settings and seed 1729.

## How the generator works

Two calibrated Gaussian providers have unequal signal strength. At high correlation the weaker one can help subtract noise from the stronger one.

Apply the joint Gaussian likelihood ratio with covariance-adjusted coefficients, including a negative coefficient when the suppression condition holds.

The generator records this reference probability for every class and example in `fit_oracle` and `test_oracle`. Use it to evaluate your fusion rule after fitting.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional name for this dataset. |
| `corr` | `0.85` | Correlation of Gaussian noise conditional on the label. Zero removes the shared noise in the block. |

## Dataset reference

Scenario ID: `calibrated_suppressor`. The default configuration has 2 models and 2 classes. The benchmark reports `brier` as its primary metric. The provider columns are `source_0`, `source_1`.

Standard panel `standard-v6` · group `error_dependence` · `capability_probe`, `operational_stress`.

Load the fixed `reference-v1` bank offline with `load_reference_dataset("calibrated_suppressor")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/correlated.py) · [Scenario catalog](../scenarios.md)
