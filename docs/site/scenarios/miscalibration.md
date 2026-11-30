# Right class, wrong confidence

Two classifiers can make equally good yes/no decisions while one routinely sounds more certain. Here each provider’s probabilities are stretched or compressed on the log-odds scale.

For example, doubling the log odds turns 75% into 90%. Both reports predict the same class, so accuracy cannot detect the change. Log loss can, especially when the confident answer is wrong.

## Try it

Set the temperature range to zero to remove the distortion, then increase it while monitoring log loss and the reliability plot.

```python
from fusionbench import generate_dataset

bank = generate_dataset("miscalibration", n_per_split=4_096, seed=1729)
variant = generate_dataset("miscalibration", n_per_split=4_096, seed=1729, temperature_range=0.0)

# First case in the modified dataset. Rows are models and columns are classes.
print(variant.test_preds[0].round(2))
print("Observed class:", variant.test_y[0])
```

## What happens on a sample of 4,096 cases?

![Right class, wrong confidence. Provider scores and the scenario diagnostic.](figures/miscalibration.png)

On the left, the dots and crosses show how well each model predicted the labels on the fitting and test examples. Lower scores are better (class-summed Brier loss). The dashed line gives the test score for the simple average of the models.

On the right, follow the two models with the smallest and largest logit multipliers. Near the diagonal, the frequency of positive labels matches the reported probability. Each point averages cases in one of ten probability intervals.

The sample uses the default settings and seed 1729.

## How the generator works

Providers first report calibrated binary evidence. Distinct positive multipliers then stretch or shrink their log odds, preserving class decisions.

Undo each multiplier and accumulate detector likelihood ratios. The historical endpoint at temperature_range = 1 retains its original clipping behavior for reproducibility.

The generator records this reference probability for every class and example in `fit_oracle` and `test_oracle`. Use it to evaluate your fusion rule after fitting.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional name for this dataset. |
| `k` | `6` | Number of providers (positive integer). |
| `accuracy` | `0.78` | Probability that an individual detector correctly identifies the binary condition it observes. Finite samples will vary. |
| `temperature_range` | `1.0` | Exponent in [0, 1] applied to the evenly spaced logit multipliers from 0.5 to 2.5. Zero makes all multipliers one. |

## Dataset reference

Scenario ID: `miscalibration`. The default configuration has 6 models and 2 classes. The benchmark reports `log_loss` as its primary metric. The provider columns are `m0`, `m1`, `m2`, `m3`, `m4`, `m5`.

Standard panel `standard-v6` · group `evidence_calibration` · `operational_stress`.

Load the fixed `reference-v1` bank offline with `load_reference_dataset("miscalibration")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/calibration.py) · [Scenario catalog](../scenarios.md)
