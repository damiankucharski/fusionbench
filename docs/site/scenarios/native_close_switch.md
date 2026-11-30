# Choose the score nearer a cutoff

Two of six scores matter. The generator picks the relevant score nearer a cutoff of about 0.422 and uses it as the chance of a positive label.

For scores of 0.10 and 0.60, the closer one is **0.60**. Change 0.60 to 0.90 and the closer one becomes **0.10**. The companion scenario native_switch makes the opposite choice on the same pair.

## Try it

Compare the two scenarios with the same seed and role settings. This tests whether a method can learn both directions of switching.

```python
from fusionbench import generate_dataset

bank = generate_dataset("native_close_switch", n_per_split=4_096, seed=1729)
variant = generate_dataset("native_close_switch", n_per_split=4_096, seed=1729, material_fraction=0.8)

# First case in the modified dataset. Rows are models and columns are classes.
print(variant.test_preds[0].round(2))
print("Observed class:", variant.test_y[0])
```

## What happens on a sample of 4,096 cases?

![Choose the score nearer a cutoff. Provider scores and the scenario diagnostic.](figures/native_close_switch.png)

On the left, the dots and crosses show how well each model predicted the labels on the fitting and test examples. Lower scores are better (class-summed Brier loss). The dashed line gives the test score for the simple average of the models.

On the right, choose one score on each axis. The color gives the chance of a positive label under the switch rule. The chart shows the rule over the whole grid, including values between the scores the generator samples.

The sample uses the default settings and seed 1729.

## How the generator works

The same anonymous feature generator as native_switch uses the operand closer to 27/64 at its default label law.

Take the closer operand, breaking ties in favor of A, and interpolate with the additive-logit control using mixing. The control is sigmoid(0.2 + 0.7 × logit(A) + 0.7 × logit(B)).

The generator records this reference probability for every class and example in `fit_oracle` and `test_oracle`. Use it to evaluate your fusion rule after fitting.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional name for this dataset. |
| `mixing` | `0.0` | Weight in [0, 1] of the additive-logit control in the label probability. Zero gives the native switch. |
| `role_seed` | `0` | Nonnegative RNG seed for assigning anonymous provider slots to roles. Independent of the sampling seed. |
| `material_fraction` | `null` | Target fraction in [0, 1] of rows where the two operands differ by at least 0.25. Null retains the original grid sampling. |

## Dataset reference

Scenario ID: `native_close_switch`. The default configuration has 6 models and 2 classes. The benchmark reports `brier` as its primary metric. The provider columns are `p0`, `p1`, `p2`, `p3`, `p4`, `p5`.

Standard panel `standard-v6` · group `structured_rules` · `capability_probe`.

Load the fixed `reference-v1` bank offline with `load_reference_dataset("native_close_switch")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/native_switch.py) · [Scenario catalog](../scenarios.md)
