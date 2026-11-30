# One condition can rescue a positive case

Several different conditions can produce the same positive label. Each condition has its own detectors. One well-supported condition is enough.

With three independent conditions whose probabilities are 90%, 10% and 10%, the chance that at least one holds is about **92%**. Averaging the three numbers would give only 37%.

## Try it

Compare cases with one active condition to those with several. A method that depends on broad agreement can miss the first group.

```python
from fusionbench import generate_dataset

bank = generate_dataset("hardrescue", n_per_split=4_096, seed=1729)
variant = generate_dataset("hardrescue", n_per_split=4_096, seed=1729, decisive_fraction=0.8)

# First case in the modified dataset. Rows are models and columns are classes.
print(variant.test_preds[0].round(2))
print("Observed class:", variant.test_y[0])
```

## What happens on a sample of 4,096 cases?

![One condition can rescue a positive case. Provider scores and the scenario diagnostic.](figures/hardrescue.png)

On the left, the dots and crosses show how well each model predicted the labels on the fitting and test examples. Lower scores are better (class-summed Brier loss). The dashed line gives the test score for the simple average of the models.

On the right, find the average model prediction on the horizontal axis. The vertical axis gives the positive probability from the known generation rule (the oracle). Above the diagonal, the average was too low. Darker cells contain more test cases.

The sample uses the default settings and seed 1729.

## How the generator works

Any one of several latent conditions can trigger the positive label. Each condition has its own replicated detectors.

Decisive case in this generator. A positive case with exactly one active condition.

Under default independent bits, subtract the product of all absence probabilities from one. With a prevalence or decisive-case intervention, integrate the OR label over the reweighted latent count distribution.

The generator records this reference probability for every class and example in `fit_oracle` and `test_oracle`. Use it to evaluate your fusion rule after fitting.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional name for this dataset. |
| `positive_prevalence` | `null` | Target positive-class fraction in [0, 1]. Null preserves its natural prevalence. |
| `decisive_fraction` | `null` | Target fraction of decisive cases within the eligible label, in [0, 1]. Null preserves the natural conditional fraction. Settings assigning positive mass to impossible cases are rejected. |
| `n_detect` | `3` | Number of alternative conditions that can trigger a positive label. |
| `accuracy` | `0.88` | Probability that an individual detector correctly identifies the binary condition it observes. Finite samples will vary. |
| `rep` | `2` | Number of independent detectors observing each latent Boolean condition. |

## Dataset reference

Scenario ID: `hardrescue`. The default configuration has 6 models and 2 classes. The benchmark reports `macro_f1` as its primary metric. The provider columns are `c0_d0`, `c0_d1`, `c1_d0`, `c1_d1`, `c2_d0`, `c2_d1`.

Standard panel `standard-v6` · group `structured_rules` · `capability_probe`.

Load the fixed `reference-v1` bank offline with `load_reference_dataset("hardrescue")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/gates.py) · [Scenario catalog](../scenarios.md)
