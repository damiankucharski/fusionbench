# Combining independent clues about several classes

Several providers each give a probability for every class. They observe independent noisy clues about the same true class.

Two providers can both favor class A but have different runners-up. Agreement on A across independent observations can make the joint answer more decisive than the arithmetic mean of their probability vectors.

## Try it

Start here when testing multiclass fusion. Increase the number of providers before moving on to settings with shared errors or particular pairs of confusable classes.

```python
from fusionbench import generate_dataset

bank = generate_dataset("multiclass_committee", n_per_split=4_096, seed=1729)
variant = generate_dataset("multiclass_committee", n_per_split=4_096, seed=1729, k=2)

# First case in the modified dataset. Rows are models and columns are classes.
print(variant.test_preds[0].round(2))
print("Observed class:", variant.test_y[0])
```

## What happens on a sample of 4,096 cases?

![Combining independent clues about several classes. Provider scores and the scenario diagnostic.](figures/multiclass_committee.png)

On the left, the dots and crosses show how well each model predicted the labels on the fitting and test examples. Lower scores are better (class-summed Brier loss). The dashed line gives the test score for the simple average of the models.

On the right, pick a row for a true class. Read across to see which classes the average prediction chose for those cases. Entries off the diagonal are mistakes.

The sample uses the default settings and seed 1729.

## How the generator works

Draw a uniform class label. Independent Gaussian logit vectors boost the correct class before the providers report normalized probabilities.

Combine the independent Gaussian logits via a strength-weighted product of reported class probabilities, normalized across the classes.

The generator records this reference probability for every class and example in `fit_oracle` and `test_oracle`. Use it to evaluate your fusion rule after fitting.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional name for this dataset. |
| `k` | `8` | Number of providers (positive integer). |
| `n_classes` | `5` | Number of class columns (positive integer, at least two, with a minimum of three for the provider panels). |
| `accuracy` | `0.6` | Controls how much the true class stands out in the noisy scores. Increasing it typically improves each model’s accuracy. |

## Dataset reference

Scenario ID: `multiclass_committee`. The default configuration has 8 models and 5 classes. The benchmark reports `macro_f1` as its primary metric. The provider columns are `m0`, `m1`, `m2`, `m3`, `m4`, `m5`, `m6`, `m7`.

Standard panel `standard-v6` · group `evidence_calibration` · `capability_probe`, `reference`.

Load the fixed `reference-v1` bank offline with `load_reference_dataset("multiclass_committee")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/calibration.py) · [Scenario catalog](../scenarios.md)
