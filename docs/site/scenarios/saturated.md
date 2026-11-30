# How much can another strong model add?

Six strong classifiers see nearly the same evidence about each case. When one makes a mistake, the others often make it too.

Imagine that all six assign high probability to the same wrong class. Agreement usually helps when observations are independent. Here much of the agreement comes from the same disturbance in all six models.

## Try it

Compare fusion with a single model while reducing the shared noise. Count how many providers the method needs for the gain it achieves.

```python
from fusionbench import generate_dataset

bank = generate_dataset("saturated", n_per_split=4_096, seed=1729)
variant = generate_dataset("saturated", n_per_split=4_096, seed=1729, corr=0.2)

# First case in the modified dataset. Rows are models and columns are classes.
print(variant.test_preds[0].round(2))
print("Observed class:", variant.test_y[0])
```

## What happens on a sample of 4,096 cases?

![How much can another strong model add?. Provider scores and the scenario diagnostic.](figures/saturated.png)

On the left, the dots and crosses show how well each model predicted the labels on the fitting and test examples. Lower scores are better (class-summed Brier loss). The dashed line gives the test score for the simple average of the models.

On the right, pick a row for a true class. Read across to see which classes the average prediction chose for those cases. Entries off the diagonal are mistakes.

The sample uses the default settings and seed 1729.

## How the generator works

High-strength multiclass predictors share most of their Gaussian logit noise. Additional columns often repeat the first provider’s evidence.

The Gaussian class posterior rescales the pooled log evidence to account for the common noise.

The generator records this reference probability for every class and example in `fit_oracle` and `test_oracle`. Use it to evaluate your fusion rule after fitting.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional name for this dataset. |
| `k` | `6` | Number of providers (positive integer). |
| `n_classes` | `4` | Number of class columns (positive integer, at least two, with a minimum of three for the provider panels). |
| `accuracy` | `0.95` | Controls how much the true class stands out in the noisy scores. Increasing it typically improves each model’s accuracy. |
| `corr` | `0.95` | Correlation of Gaussian noise conditional on the label. Zero removes the shared noise in the block. |

## Dataset reference

Scenario ID: `saturated`. The default configuration has 6 models and 4 classes. The benchmark reports `macro_f1` as its primary metric. The provider columns are `m0`, `m1`, `m2`, `m3`, `m4`, `m5`.

Standard panel `standard-v6` · group `error_dependence` · `operational_stress`.

Load the fixed `reference-v1` bank offline with `load_reference_dataset("saturated")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/committee.py) · [Scenario catalog](../scenarios.md)
