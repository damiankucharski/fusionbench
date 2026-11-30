# Which expert should you listen to?

Two experts take turns being useful. A third model tells you which region the case probably belongs to. Its score concerns the region, while the experts’ scores concern the label.

Suppose expert A reports 90% and expert B reports 10%. If the selector gives an 80% chance that B is the active expert, the combined probability is **26%**. Simply averaging the two experts would give 50% regardless of the selector.

## Try it

Weaken the selector while keeping expert quality fixed. This tests whether a method uses context and handles uncertainty about which expert applies.

```python
from fusionbench import generate_dataset

bank = generate_dataset("gated_experts", n_per_split=4_096, seed=1729)
variant = generate_dataset("gated_experts", n_per_split=4_096, seed=1729, acc_select=0.55)

# First case in the modified dataset. Rows are models and columns are classes.
print(variant.test_preds[0].round(2))
print("Observed class:", variant.test_y[0])
```

## What happens on a sample of 4,096 cases?

![Which expert should you listen to?. Provider scores and the scenario diagnostic.](figures/gated_experts.png)

On the left, the dots and crosses show how well each model predicted the labels on the fitting and test examples. Lower scores are better (class-summed Brier loss). The dashed line gives the test score for the simple average of the models.

On the right, find the average model prediction on the horizontal axis. The vertical axis gives the positive probability from the known generation rule (the oracle). Above the diagonal, the average was too low. Darker cells contain more test cases.

The sample uses the default settings and seed 1729.

## How the generator works

A noisy selector reports the probability of a latent region. In each region one expert observes the label while the other predicts an independent distractor.

Mix the expert probabilities row by row using the selector probability s, as (1 − s) × expert A + s × expert B.

The generator records this reference probability for every class and example in `fit_oracle` and `test_oracle`. Use it to evaluate your fusion rule after fitting.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional name for this dataset. |
| `acc_select` | `0.92` | Nominal accuracy of the region selector. |
| `acc_expert` | `0.9` | Nominal accuracy of each specialist in its own region. |

## Dataset reference

Scenario ID: `gated_experts`. The default configuration has 3 models and 2 classes. The benchmark reports `macro_f1` as its primary metric. The provider columns are `selector`, `expert_a`, `expert_b`.

Standard panel `standard-v6` · group `context_routing` · `capability_probe`.

Load the fixed `reference-v1` bank offline with `load_reference_dataset("gated_experts")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/mixture.py) · [Scenario catalog](../scenarios.md)
