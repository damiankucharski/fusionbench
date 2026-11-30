# When some models know nothing

Four models have information about the label. Six more give answers close to 50% regardless of the case. What happens when you put all ten on equal footing?

Suppose the four useful models report 80% and the six others report 50%. The mean falls to 62%. The six extra answers have made a positive prediction sound less certain even though they supplied no evidence against it.

## Try it

Keep the four useful models and add uninformative ones. Check whether confidence deteriorates before the predicted class changes.

```python
from fusionbench import generate_dataset

bank = generate_dataset("deadweight", n_per_split=4_096, seed=1729)
variant = generate_dataset("deadweight", n_per_split=4_096, seed=1729, n_bad=0)

# First case in the modified dataset. Rows are models and columns are classes.
print(variant.test_preds[0].round(2))
print("Observed class:", variant.test_y[0])
```

## What happens on a sample of 4,096 cases?

![When some models know nothing. Provider scores and the scenario diagnostic.](figures/deadweight.png)

On the left, the dots and crosses show how well each model predicted the labels on the fitting and test examples. Lower scores are better (class-summed Brier loss). The dashed line gives the test score for the simple average of the models.

On the right, find the average model prediction on the horizontal axis. The vertical axis gives the positive probability from the known generation rule (the oracle). Above the diagonal, the average was too low. Darker cells contain more test cases.

The sample uses the default settings and seed 1729.

## How the generator works

A block of calibrated detectors observes the binary label. The rest report independent random scores concentrated near 0.5.

Sum the log odds of the informative providers only. The ignored reports contribute a likelihood ratio of one.

The generator records this reference probability for every class and example in `fit_oracle` and `test_oracle`. Use it to evaluate your fusion rule after fitting.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional name for this dataset. |
| `n_good` | `4` | Number of label-informative providers. |
| `n_bad` | `6` | Number of label-independent providers near 0.5. |
| `accuracy` | `0.82` | Probability that an individual detector correctly identifies the binary condition it observes. Finite samples will vary. |

## Dataset reference

Scenario ID: `deadweight`. The default configuration has 10 models and 2 classes. The benchmark reports `macro_f1` as its primary metric. The provider columns are `good0`, `good1`, `good2`, `good3`, `bad0`, `bad1`, `bad2`, `bad3`, …, `bad5`.

Standard panel `standard-v6` · group `pool_selection` · `operational_stress`.

Load the fixed `reference-v1` bank offline with `load_reference_dataset("deadweight")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/committee.py) · [Scenario catalog](../scenarios.md)
