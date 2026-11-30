# One missing condition breaks the chain

A positive outcome requires every condition to hold. Several noisy detectors observe each link in the chain.

Even if four independent conditions each have a 90% chance of holding, the chance that **all four** hold is about 66%. A single much weaker link brings that probability down further.

## Try it

Increase the number of required conditions and inspect negative cases in which only one failed. These are the cases a simple vote can most easily miss.

```python
from fusionbench import generate_dataset

bank = generate_dataset("weakest_link", n_per_split=4_096, seed=1729)
variant = generate_dataset("weakest_link", n_per_split=4_096, seed=1729, m=2)

# First case in the modified dataset. Rows are models and columns are classes.
print(variant.test_preds[0].round(2))
print("Observed class:", variant.test_y[0])
```

## What happens on a sample of 4,096 cases?

![One missing condition breaks the chain. Provider scores and the scenario diagnostic.](figures/weakest_link.png)

On the left, the dots and crosses show how well each model predicted the labels on the fitting and test examples. Lower scores are better (class-summed Brier loss). The dashed line gives the test score for the simple average of the models.

On the right, find the average model prediction on the horizontal axis. The vertical axis gives the positive probability from the known generation rule (the oracle). Above the diagonal, the average was too low. Darker cells contain more test cases.

The sample uses the default settings and seed 1729.

## How the generator works

Every latent condition must hold for a positive label. Each has its own group of detectors.

Decisive case in this generator. A negative case with exactly one failed condition.

Under default independent bits, multiply the condition posteriors. With a prevalence or decisive-case intervention, integrate the conjunction under the reweighted latent count distribution.

The generator records this reference probability for every class and example in `fit_oracle` and `test_oracle`. Use it to evaluate your fusion rule after fitting.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional name for this dataset. |
| `positive_prevalence` | `null` | Target positive-class fraction in [0, 1]. Null preserves its natural prevalence. |
| `decisive_fraction` | `null` | Target fraction of decisive cases within the eligible label, in [0, 1]. Null preserves the natural conditional fraction. Settings assigning positive mass to impossible cases are rejected. |
| `m` | `4` | Number of required conditions in the conjunction. |
| `accuracy` | `0.85` | Probability that an individual detector correctly identifies the binary condition it observes. Finite samples will vary. |
| `rep` | `2` | Number of independent detectors observing each latent Boolean condition. |

## Dataset reference

Scenario ID: `weakest_link`. The default configuration has 8 models and 2 classes. The benchmark reports `macro_f1` as its primary metric. The provider columns are `link0_d0`, `link0_d1`, `link1_d0`, `link1_d1`, `link2_d0`, `link2_d1`, `link3_d0`, `link3_d1`.

Standard panel `standard-v6` · group `structured_rules` · `capability_probe`.

Load the fixed `reference-v1` bank offline with `load_reference_dataset("weakest_link")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/gates.py) · [Scenario catalog](../scenarios.md)
