# Finding three useful models among a hundred

Only three of the hundred models at the default settings see anything related to the label. With a small fitting set, some of the other 97 can still look good by chance.

If you rank the models using 50 labeled cases, you give 97 irrelevant models a chance to land near the top. A good fit score alone tells you little about whether you found one of the three useful ones. The provider names reveal the roles for inspection, so keep names out of model selection when testing discovery.

## Try it

Keep three useful models and vary the number of distractors or the number of labeled fitting cases. Record test performance and which models were selected.

```python
from fusionbench import generate_dataset

bank = generate_dataset("needle", n_per_split=4_096, seed=1729)
variant = generate_dataset("needle", n_per_split=4_096, seed=1729, n_bad=7)

# First case in the modified dataset. Rows are models and columns are classes.
print(variant.test_preds[0].round(2))
print("Observed class:", variant.test_y[0])
```

## What happens on a sample of 4,096 cases?

![Finding three useful models among a hundred. Provider scores and the scenario diagnostic.](figures/needle.png)

On the left, the dots and crosses show how well each model predicted the labels on the fitting and test examples. Lower scores are better (class-summed Brier loss). The dashed line gives the test score for the simple average of the models.

On the right, find the average model prediction on the horizontal axis. The vertical axis gives the positive probability from the known generation rule (the oracle). Above the diagonal, the average was too low. Darker cells contain more test cases.

The sample uses the default settings and seed 1729.

## How the generator works

The deadweight generator with a much wider pool. Under defaults only 3 of 100 providers observe the label.

Sum the log odds of the three informative providers at defaults. The same rule applies when their number is changed.

The generator records this reference probability for every class and example in `fit_oracle` and `test_oracle`. Use it to evaluate your fusion rule after fitting.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional name for this dataset. |
| `n_good` | `3` | Number of label-informative providers. |
| `n_bad` | `97` | Number of label-independent providers near 0.5. |
| `accuracy` | `0.8` | Probability that an individual detector correctly identifies the binary condition it observes. Finite samples will vary. |

## Dataset reference

Scenario ID: `needle`. The default configuration has 100 models and 2 classes. The benchmark reports `macro_f1` as its primary metric. The provider columns are `good0`, `good1`, `good2`, `bad0`, `bad1`, `bad2`, `bad3`, `bad4`, …, `bad96`.

Standard panel `standard-v6` · group `pool_selection` · `operational_stress`.

Load the fixed `reference-v1` bank offline with `load_reference_dataset("needle")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/committee.py) · [Scenario catalog](../scenarios.md)
