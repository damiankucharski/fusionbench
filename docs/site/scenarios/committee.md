# When independent models agree

Two models examine the same case. Each puts the chance of a positive result at 75%. Their average is still 75%. Should the second opinion increase your confidence?

Here it should. Positive and negative cases are equally likely, the models are calibrated, and each gets a fresh noisy measurement. A report of 75% changes even odds to 3 to 1. Two such reports give 9 to 1, or **90%**. If the second model reports 25% instead, the two pieces of evidence cancel and the answer returns to 50%.

## Try it

Start with two models, then try ten with the same individual accuracy. Compare the probabilities as well as the class decisions. Both 75% and 90% predict the positive class, so accuracy alone misses the difference.

```python
from fusionbench import generate_dataset

bank = generate_dataset("committee", n_per_split=4_096, seed=1729)
variant = generate_dataset("committee", n_per_split=4_096, seed=1729, k=2)

# First case in the modified dataset. Rows are models and columns are classes.
print(variant.test_preds[0].round(2))
print("Observed class:", variant.test_y[0])
```

## What happens on a sample of 4,096 cases?

![When independent models agree. Provider scores and the scenario diagnostic.](figures/committee.png)

On the left, the dots and crosses show how well each model predicted the labels on the fitting and test examples. Lower scores are better (class-summed Brier loss). The dashed line gives the test score for the simple average of the models.

On the right, find the average model prediction on the horizontal axis. The vertical axis gives the positive probability from the known generation rule (the oracle). Above the diagonal, the average was too low. Darker cells contain more test cases.

The sample uses the default settings and seed 1729.

## How the generator works

The generator flips a fair coin to choose the true class. Each model then gets its own noisy reading. Readings tend to be higher for positives and lower for negatives. A model turns its reading into a probability. Across many cases on which it reports about 75%, roughly three in four are positive. This property is called calibration.

The oracle is the answer you could give if you knew exactly how the reports were generated. Here you can compute it by multiplying the odds from each independent reading. For a probability p, the odds are p/(1 − p). A model that reports 50% contributes a factor of one, so it leaves the other evidence unchanged.

The generator records this reference probability for every class and example in `fit_oracle` and `test_oracle`. Use it to evaluate your fusion rule after fitting.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional name for this dataset. |
| `k` | `10` | Number of providers (positive integer). |
| `accuracy` | `0.75` | Probability that an individual detector correctly identifies the binary condition it observes. Finite samples will vary. |

## Dataset reference

Scenario ID: `committee`. The default configuration has 10 models and 2 classes. The benchmark reports `macro_f1` as its primary metric. The provider columns are `m0`, `m1`, `m2`, `m3`, `m4`, `m5`, `m6`, `m7`, …, `m9`.

Standard panel `standard-v6` · group `evidence_calibration` · `capability_probe`, `reference`.

Load the fixed `reference-v1` bank offline with `load_reference_dataset("committee")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/committee.py) · [Scenario catalog](../scenarios.md)
