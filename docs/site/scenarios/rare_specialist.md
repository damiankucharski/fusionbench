# A model worth listening to on rare cases

A generalist helps everywhere. A specialist helps in one region and guesses elsewhere. A third report gives a noisy clue about whether the case is in that region.

At the default settings about one in ten cases belongs to the specialist’s region. A global ranking mostly measures how the specialist behaves on the other nine. Its usefulness on the rare cases can disappear in that average.

## Try it

Vary the region frequency and the cue accuracy separately. Those changes test different problems: seeing enough specialist cases and recognizing them when they occur.

```python
from fusionbench import generate_dataset

bank = generate_dataset("rare_specialist", n_per_split=4_096, seed=1729)
variant = generate_dataset("rare_specialist", n_per_split=4_096, seed=1729, region_prevalence=0.02)

# First case in the modified dataset. Rows are models and columns are classes.
print(variant.test_preds[0].round(2))
print("Observed class:", variant.test_y[0])
```

## What happens on a sample of 4,096 cases?

![A model worth listening to on rare cases. Provider scores and the scenario diagnostic.](figures/rare_specialist.png)

On the left, the dots and crosses show how well each model predicted the labels on the fitting and test examples. Lower scores are better (class-summed Brier loss). The dashed line gives the test score for the simple average of the models.

On the right, find the average model prediction on the horizontal axis. The vertical axis gives the positive probability from the known generation rule (the oracle). Above the diagonal, the average was too low. Darker cells contain more test cases.

The sample uses the default settings and seed 1729.

## How the generator works

A stable generalist, a regional specialist and a noisy routing cue report binary scores. The specialist is at chance outside its region.

Sum the binary vote likelihoods over the unobserved region using the observed cue.

The generator records this reference probability for every class and example in `fit_oracle` and `test_oracle`. Use it to evaluate your fusion rule after fitting.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional name for this dataset. |
| `region_prevalence` | `0.1` | Fraction of rows from the specialist region, in [0, 1]. |
| `specialist_gain` | `0.4` | Specialist accuracy above chance in its region, in [0, 0.5]. |
| `cue_accuracy` | `0.85` | Accuracy of the binary region cue, in [0.5, 1]. |
| `generalist_accuracy` | `0.75` | Accuracy of the generalist in either region, in [0.5, 1]. |

## Dataset reference

Scenario ID: `rare_specialist`. The default configuration has 3 models and 2 classes. The benchmark reports `brier` as its primary metric. The provider columns are `generalist`, `specialist`, `routing_cue`.

Standard panel `standard-v6` · group `context_routing` · `capability_probe`, `operational_stress`.

Load the fixed `reference-v3` bank offline with `load_reference_dataset("rare_specialist")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/rare_specialist.py) · [Scenario catalog](../scenarios.md)
