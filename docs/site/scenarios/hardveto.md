# A positive signal that safety can veto

An event counts as positive only if it is both present and safe. Some detectors look for presence. Others look for safety.

Suppose the combined presence detectors give a 90% chance of presence and the safety detectors give a 10% chance of safety. Under the default independent conditions the chance of both is **9%**. An average of the two numbers gives 50%.

## Try it

Look specifically at cases where the event is present but unsafe. Increase their share among negative examples to test whether the method learned the veto.

```python
from fusionbench import generate_dataset

bank = generate_dataset("hardveto", n_per_split=4_096, seed=1729)
variant = generate_dataset("hardveto", n_per_split=4_096, seed=1729, decisive_fraction=0.8)

# First case in the modified dataset. Rows are models and columns are classes.
print(variant.test_preds[0].round(2))
print("Observed class:", variant.test_y[0])
```

## What happens on a sample of 4,096 cases?

![A positive signal that safety can veto. Provider scores and the scenario diagnostic.](figures/hardveto.png)

On the left, the dots and crosses show how well each model predicted the labels on the fitting and test examples. Lower scores are better (class-summed Brier loss). The dashed line gives the test score for the simple average of the models.

On the right, find the average model prediction on the horizontal axis. The vertical axis gives the positive probability from the known generation rule (the oracle). Above the diagonal, the average was too low. Darker cells contain more test cases.

The sample uses the default settings and seed 1729.

## How the generator works

The positive label requires both presence and safety. Separate groups of detectors observe these two conditions.

Decisive case in this generator. A negative case with presence and failed safety.

Under default independent bits, multiply the detector-derived presence and safety posteriors. With a prevalence or decisive-case intervention, integrate over Boolean states under the reweighted prior.

The generator records this reference probability for every class and example in `fit_oracle` and `test_oracle`. Use it to evaluate your fusion rule after fitting.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional name for this dataset. |
| `positive_prevalence` | `null` | Target positive-class fraction in [0, 1]. Null preserves its natural prevalence. |
| `decisive_fraction` | `null` | Target fraction of decisive cases within the eligible label, in [0, 1]. Null preserves the natural conditional fraction. Settings assigning positive mass to impossible cases are rejected. |
| `acc_detect` | `0.85` | Nominal accuracy of a presence detector. |
| `acc_veto` | `0.88` | Nominal accuracy of a safety detector. |
| `rep` | `3` | Number of independent detectors observing each latent Boolean condition. |

## Dataset reference

Scenario ID: `hardveto`. The default configuration has 6 models and 2 classes. The benchmark reports `macro_f1` as its primary metric. The provider columns are `detect0`, `detect1`, `detect2`, `veto0`, `veto1`, `veto2`.

Standard panel `standard-v6` · group `structured_rules` · `capability_probe`.

Load the fixed `reference-v1` bank offline with `load_reference_dataset("hardveto")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/gates.py) · [Scenario catalog](../scenarios.md)
