# Two different routes to the same outcome

Think of two routes to a positive outcome. The first requires A and B together. The second requires C and D together. Either complete route is enough.

Strong evidence for A and C alone completes neither route. Equally strong evidence for A and B completes the first. A method that only counts the number of supported conditions treats those cases alike.

## Try it

Make cases that succeed only via C and D rare during fitting. Check whether the method still recognizes that second route on held-out cases.

```python
from fusionbench import generate_dataset

bank = generate_dataset("two_pathways", n_per_split=4_096, seed=1729)
variant = generate_dataset("two_pathways", n_per_split=4_096, seed=1729, decisive_fraction=0.05)

# First case in the modified dataset. Rows are models and columns are classes.
print(variant.test_preds[0].round(2))
print("Observed class:", variant.test_y[0])
```

## What happens on a sample of 4,096 cases?

![Two different routes to the same outcome. Provider scores and the scenario diagnostic.](figures/two_pathways.png)

On the left, the dots and crosses show how well each model predicted the labels on the fitting and test examples. Lower scores are better (class-summed Brier loss). The dashed line gives the test score for the simple average of the models.

On the right, find the average model prediction on the horizontal axis. The vertical axis gives the positive probability from the known generation rule (the oracle). Above the diagonal, the average was too low. Darker cells contain more test cases.

The sample uses the default settings and seed 1729.

## How the generator works

Four latent conditions form two disjoint routes. The label is positive if A and B hold, or if C and D hold.

Decisive case in this generator. A positive case where only the second pathway is satisfied.

Under the default independent-bit prior, form one product per path and combine the path probabilities with noisy OR. With prevalence interventions, the oracle sums detector likelihoods over the reweighted Boolean states.

The generator records this reference probability for every class and example in `fit_oracle` and `test_oracle`. Use it to evaluate your fusion rule after fitting.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional name for this dataset. |
| `positive_prevalence` | `null` | Target positive-class fraction in [0, 1]. Null preserves its natural prevalence. |
| `decisive_fraction` | `null` | Target fraction of decisive cases within the eligible label, in [0, 1]. Null preserves the natural conditional fraction. Settings assigning positive mass to impossible cases are rejected. |
| `accuracy` | `0.9` | Probability that an individual detector correctly identifies the binary condition it observes. Finite samples will vary. |
| `rep` | `3` | Number of independent detectors observing each latent Boolean condition. |

## Dataset reference

Scenario ID: `two_pathways`. The default configuration has 12 models and 2 classes. The benchmark reports `macro_f1` as its primary metric. The provider columns are `a_d0`, `a_d1`, `a_d2`, `b_d0`, `b_d1`, `b_d2`, `c_d0`, `c_d1`, …, `d_d2`.

Standard panel `standard-v6` · group `structured_rules` · `capability_probe`.

Load the fixed `reference-v1` bank offline with `load_reference_dataset("two_pathways")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/gates.py) · [Scenario catalog](../scenarios.md)
