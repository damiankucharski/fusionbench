# Finding apparent improvements by chance

One anchor model already gives the true positive probability in the default setting. Other candidates can resemble the label on the fitting examples, but they add no information once you know the anchor score.

Suppose one of fifteen candidates beats the anchor on a small fitting set. The benchmark lets you check whether that apparent gain survives a fresh draw. A separate control gives exactly one candidate genuinely useful information.

## Try it

Grow the candidate pool with the positive control off and then turn it on. A good selection method should avoid false discoveries and still find a real improvement.

```python
from fusionbench import generate_dataset

bank = generate_dataset("redundant_pool", n_per_split=4_096, seed=1729)
variant = generate_dataset("redundant_pool", n_per_split=4_096, seed=1729, positive_control=True)

# First case in the modified dataset. Rows are models and columns are classes.
print(variant.test_preds[0].round(2))
print("Observed class:", variant.test_y[0])
```

## What happens on a sample of 4,096 cases?

![Finding apparent improvements by chance. Provider scores and the scenario diagnostic.](figures/redundant_pool.png)

On the left, the dots and crosses show how well each model predicted the labels on the fitting and test examples. Lower scores are better (class-summed Brier loss). The dashed line gives the test score for the simple average of the models.

On the right, find the average model prediction on the horizontal axis. The vertical axis gives the positive probability from the known generation rule (the oracle). Above the diagonal, the average was too low. Darker cells contain more test cases.

The sample uses the default settings and seed 1729.

## How the generator works

An informative anchor is joined by anonymous candidates. The null candidates add no conditional label information. The positive control introduces one informed candidate.

Return the anchor posterior in the null arm. In the positive arm, return the informed candidate’s report, which already incorporates the anchor posterior and the extra vote likelihood.

The generator records this reference probability for every class and example in `fit_oracle` and `test_oracle`. Use it to evaluate your fusion rule after fitting.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional name for this dataset. |
| `n_candidates` | `15` | Number of anonymous candidates in addition to the anchor. Zero is valid for the null arm. |
| `positive_control` | `false` | Enable one candidate with genuine label information. Requires at least one candidate. |
| `candidate_accuracy` | `0.8` | Accuracy of the informed candidate when the positive control is enabled, in [0.5, 1]. |
| `role_seed` | `0` | Nonnegative RNG seed for assigning anonymous provider slots to roles. Independent of the sampling seed. |

## Dataset reference

Scenario ID: `redundant_pool`. The default configuration has 16 models and 2 classes. The benchmark reports `brier` as its primary metric. The provider columns are `model_0`, `model_1`, `model_2`, `model_3`, `model_4`, `model_5`, `model_6`, `model_7`, …, `model_15`.

Standard panel `standard-v6` · group `pool_selection` · `operational_stress`, `reference`.

Load the fixed `reference-v3` bank offline with `load_reference_dataset("redundant_pool")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/redundant_pool.py) · [Scenario catalog](../scenarios.md)
