# When disagreement is the signal

Two hidden switches determine the label. The result is positive when exactly one switch is on. Separate detectors observe each switch.

Knowing that the first switch is on tells you nothing about the label while the second switch is equally likely to be on or off. Knowing both switch states determines the label. Ranking detectors individually can therefore miss a useful pair.

## Try it

Reduce the accuracy of detectors for the second switch. A successful method needs information about both switches.

```python
from fusionbench import generate_dataset

bank = generate_dataset("parity", n_per_split=4_096, seed=1729)
variant = generate_dataset("parity", n_per_split=4_096, seed=1729, second_accuracy=0.55)

# First case in the modified dataset. Rows are models and columns are classes.
print(variant.test_preds[0].round(2))
print("Observed class:", variant.test_y[0])
```

## What happens on a sample of 4,096 cases?

![When disagreement is the signal. Provider scores and the scenario diagnostic.](figures/parity.png)

On the left, the dots and crosses show how well each model predicted the labels on the fitting and test examples. Lower scores are better (class-summed Brier loss). The dashed line gives the test score for the simple average of the models.

On the right, find the average model prediction on the horizontal axis. The vertical axis gives the positive probability from the known generation rule (the oracle). Above the diagonal, the average was too low. Darker cells contain more test cases.

The sample uses the default settings and seed 1729.

## How the generator works

A balanced pair of latent bits determines the label by XOR. Detectors report each bit separately. With balanced bits, a detector of either bit alone has no marginal label information.

For bit posteriors a and b, evaluate a(1 − b) + (1 − a)b.

The generator records this reference probability for every class and example in `fit_oracle` and `test_oracle`. Use it to evaluate your fusion rule after fitting.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional name for this dataset. |
| `accuracy` | `0.92` | Probability that an individual detector correctly identifies the binary condition it observes. Finite samples will vary. |
| `rep` | `2` | Number of independent detectors observing each latent Boolean condition. |
| `second_accuracy` | `null` | Nominal accuracy of detectors for the second XOR operand. Null uses the same accuracy as the first. Explicit values lie in [0.5, 1). |

## Dataset reference

Scenario ID: `parity`. The default configuration has 4 models and 2 classes. The benchmark reports `macro_f1` as its primary metric. The provider columns are `c0_d0`, `c0_d1`, `c1_d0`, `c1_d1`.

Standard panel `standard-v6` · group `structured_rules` · `capability_probe`.

Load the fixed `reference-v1` bank offline with `load_reference_dataset("parity")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/gates.py) · [Scenario catalog](../scenarios.md)
