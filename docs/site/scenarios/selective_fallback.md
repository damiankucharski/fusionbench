# What does a report of 50% mean?

A fallible model sometimes returns 50% because it is unavailable. It can also return 50% when it is available but uncertain. A second model always gives a report.

If fallback happens mostly on difficult cases, a 50% report carries information about the difficulty of the case. If it happens at random, the same number has a different interpretation.

## Try it

Keep the fallback rate fixed and change which rows receive it. Then expose the availability flag to see how much uncertainty came from the two meanings of 50%.

```python
from fusionbench import generate_dataset

bank = generate_dataset("selective_fallback", n_per_split=4_096, seed=1729)
variant = generate_dataset("selective_fallback", n_per_split=4_096, seed=1729, mechanism='random')

# First case in the modified dataset. Rows are models and columns are classes.
print(variant.test_preds[0].round(2))
print("Observed class:", variant.test_y[0])
```

## What happens on a sample of 4,096 cases?

![What does a report of 50% mean?. Provider scores and the scenario diagnostic.](figures/selective_fallback.png)

On the left, the dots and crosses show how well each model predicted the labels on the fitting and test examples. Lower scores are better (class-summed Brier loss). The dashed line gives the test score for the simple average of the models.

On the right, find the average model prediction on the horizontal axis. The vertical axis gives the positive probability from the known generation rule (the oracle). Above the diagonal, the average was too low. Darker cells contain more test cases.

The sample uses the default settings and seed 1729.

## How the generator works

A reference provider and a fallible provider see the same task. The fallible provider may output a neutral fallback, also used by genuinely uncertain reports. Fallback can depend on hidden difficulty.

Marginalize latent difficulty and unavailable or genuinely neutral states consistent with the reports. If the availability flag is exposed, condition on it as well.

The generator records this reference probability for every class and example in `fit_oracle` and `test_oracle`. Use it to evaluate your fusion rule after fitting.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional name for this dataset. |
| `fallback_rate` | `0.25` | Target fallback probability in [0, 1]. |
| `mechanism` | `"difficulty"` | Use `difficulty` for difficulty-dependent fallback or `random` for random fallback. |
| `expose_flag` | `false` | Add a third report revealing whether the fallible provider returned its fallback. |
| `hard_fraction` | `0.3` | Target proportion of difficult rows, in [0, 1]. |
| `neutral_rate` | `0.2` | Probability in [0, 1] of a neutral vote from an available fallible provider. |

## Dataset reference

Scenario ID: `selective_fallback`. The default configuration has 2 models and 2 classes. The benchmark reports `brier` as its primary metric. The provider columns are `reference`, `fallible`.

Standard panel `standard-v6` · group `context_routing` · `operational_stress`.

Load the fixed `reference-v3` bank offline with `load_reference_dataset("selective_fallback")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/selective_fallback.py) · [Scenario catalog](../scenarios.md)
