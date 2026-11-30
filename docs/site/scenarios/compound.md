# A rescue helps only if the safety check passes

A case is positive if either the main condition or a backup condition holds, provided it also passes a safety check.

When the main condition fails, evidence for the backup should raise the prediction on a safe case. The same backup evidence cannot rescue an unsafe case. The value of one detector depends on what the others measured.

## Try it

Change how often the backup is the only successful route. Inspect those rescued cases alongside cases rejected by safety.

```python
from fusionbench import generate_dataset

bank = generate_dataset("compound", n_per_split=4_096, seed=1729)
variant = generate_dataset("compound", n_per_split=4_096, seed=1729, decisive_fraction=0.1)

# First case in the modified dataset. Rows are models and columns are classes.
print(variant.test_preds[0].round(2))
print("Observed class:", variant.test_y[0])
```

## What happens on a sample of 4,096 cases?

![A rescue helps only if the safety check passes. Provider scores and the scenario diagnostic.](figures/compound.png)

On the left, the dots and crosses show how well each model predicted the labels on the fitting and test examples. Lower scores are better (class-summed Brier loss). The dashed line gives the test score for the simple average of the models.

On the right, find the average model prediction on the horizontal axis. The vertical axis gives the positive probability from the known generation rule (the oracle). Above the diagonal, the average was too low. Darker cells contain more test cases.

The sample uses the default settings and seed 1729.

## How the generator works

The label requires safety and at least one of a core or rescue condition. Detectors observe each of those three conditions separately.

Decisive case in this generator. A positive case with rescue and safety but without the core condition.

Under the default independent-bit prior, multiply the safety posterior by the noisy OR of core and rescue. Prevalence interventions reweight the Boolean patterns before posterior inference.

The generator records this reference probability for every class and example in `fit_oracle` and `test_oracle`. Use it to evaluate your fusion rule after fitting.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional name for this dataset. |
| `positive_prevalence` | `null` | Target positive-class fraction in [0, 1]. Null preserves its natural prevalence. |
| `decisive_fraction` | `null` | Target fraction of decisive cases within the eligible label, in [0, 1]. Null preserves the natural conditional fraction. Settings assigning positive mass to impossible cases are rejected. |
| `acc_core` | `0.78` | Nominal accuracy of the core-condition detectors. |
| `acc_rescue` | `0.9` | Nominal accuracy of the rescue-condition detectors. |
| `acc_safe` | `0.9` | Nominal accuracy of the safety-condition detectors. |
| `rep` | `3` | Number of independent detectors observing each latent Boolean condition. |

## Dataset reference

Scenario ID: `compound`. The default configuration has 9 models and 2 classes. The benchmark reports `macro_f1` as its primary metric. The provider columns are `core0`, `core1`, `core2`, `rescue0`, `rescue1`, `rescue2`, `safe0`, `safe1`, …, `safe2`.

Standard panel `standard-v6` · group `structured_rules` · `capability_probe`.

Load the fixed `reference-v1` bank offline with `load_reference_dataset("compound")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/gates.py) · [Scenario catalog](../scenarios.md)
