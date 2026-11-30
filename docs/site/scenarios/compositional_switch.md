# Pick the stronger of two pairs

Four of the six models form two pairs. Each pair contributes its lower score, and the higher of those two contributions sets the probability of a positive label.

Suppose the pairs report (0.90, 0.20) and (0.55, 0.60). Their lower scores are 0.20 and 0.55, so the answer is **0.55**. Raising 0.90 to 0.99 does nothing because the other member of its pair still limits it.

## Try it

Change how frequently the generator presents cases that distinguish the operands. Compare with the additive rule on the same score inputs.

```python
from fusionbench import generate_dataset

bank = generate_dataset("compositional_switch", n_per_split=4_096, seed=1729)
variant = generate_dataset("compositional_switch", n_per_split=4_096, seed=1729, law='logit')

# First case in the modified dataset. Rows are models and columns are classes.
print(variant.test_preds[0].round(2))
print("Observed class:", variant.test_y[0])
```

## What happens on a sample of 4,096 cases?

![Pick the stronger of two pairs. Provider scores and the scenario diagnostic.](figures/compositional_switch.png)

On the left, the dots and crosses show how well each model predicted the labels on the fitting and test examples. Lower scores are better (class-summed Brier loss). The dashed line gives the test score for the simple average of the models.

On the right, each dot represents one case. The axes show the lower score in each pair. The color follows whichever pair has the larger value.

The sample uses the default settings and seed 1729.

## How the generator works

Four of six anonymous scores determine the default label probability through max(min(A, B), min(C, D)). The corner component produces cases where individual operands matter.

Evaluate the planted max/min expression at composition, or the configured additive-logit control at logit.

The generator records this reference probability for every class and example in `fit_oracle` and `test_oracle`. Use it to evaluate your fusion rule after fitting.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional name for this dataset. |
| `law` | `"composition"` | Label probability rule, either `composition` or `logit`. The provider inputs can be held fixed. |
| `role_seed` | `0` | Nonnegative RNG seed for assigning anonymous provider slots to roles. Independent of the sampling seed. |
| `corner_probability` | `0.5` | Probability in [0, 1] of drawing from the informative corner component rather than the ordinary score component. |

## Dataset reference

Scenario ID: `compositional_switch`. The default configuration has 6 models and 2 classes. The benchmark reports `brier` as its primary metric. The provider columns are `p0`, `p1`, `p2`, `p3`, `p4`, `p5`.

Standard panel `standard-v6` · group `structured_rules` · `capability_probe`.

Load the fixed `reference-v1` bank offline with `load_reference_dataset("compositional_switch")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/compositional_switch.py) · [Scenario catalog](../scenarios.md)
