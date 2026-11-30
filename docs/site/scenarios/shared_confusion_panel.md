# Choose which classes look alike

This generator lets you decide where the most plausible wrong answer goes. Supply a matrix whose rows are true classes and whose columns are preferred wrong classes.

For a true class A, give B all the destination weight and enable swaps. Each affected provider moves its largest wrong-class score to B while keeping the score of A fixed. Provider-specific matrices can make one model favor C instead.

## Try it

Compare zero swap strength with a populated matrix at full strength. This tests whether a method can use the identities of competing classes as well as the probability given to the leading class.

```python
from fusionbench import generate_dataset

bank = generate_dataset("shared_confusion_panel", n_per_split=4_096, seed=1729)
variant = generate_dataset("shared_confusion_panel", n_per_split=4_096, seed=1729, n_classes=3, strength=1.0, shared_matrix=[[0, 1, 0], [1, 0, 0], [0, 0, 0]])

# First case in the modified dataset. Rows are models and columns are classes.
print(variant.test_preds[0].round(2))
print("Observed class:", variant.test_y[0])
```

## What happens on a sample of 4,096 cases?

![Choose which classes look alike. Provider scores and the scenario diagnostic.](figures/shared_confusion_panel.png)

On the left, the dots and crosses show how well each model predicted the labels on the fitting and test examples. Lower scores are better (class-summed Brier loss). The dashed line gives the test score for the simple average of the models.

On the right, pick a row for a true class. Read across to see which classes the average prediction chose for those cases. Entries off the diagonal are mistakes.

The sample uses the default settings and seed 1729.

## How the generator works

Extend the multiclass provider panel with controlled class-to-class confusions by swapping two incorrect class scores. A shared matrix gives common destinations and optional provider matrices add deviations.

No analytic posterior is exposed. The destination matrices define injected confusions in the generator, and do not by themselves determine the posterior given the reports.

The dataset stores `None` in `fit_oracle` and `test_oracle`. Use the held-out labels to score your method.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional name for this dataset. |
| `n_classes` | `10` | Number of class columns (positive integer, at least two, with a minimum of three for the provider panels). |
| `separation` | `6.0` | Nonnegative true-class logit boost before multiplying by difficulty and provider strength. |
| `hard_fraction` | `0.15` | Target proportion of difficult rows, in [0, 1]. |
| `hard_scale` | `0.55` | Multiplier in [0, 1] on the boost for difficult rows. |
| `shared_error` | `0.65` | Fraction in [0, 1] of Gaussian class-logit noise shared across providers. |
| `strengths` | `[1.0, 0.9, 0.8]` | Three nonnegative multipliers on the true-class boost, one per provider. |
| `temperatures` | `[1.5, 1.0, 0.75]` | Three positive divisors on logits before softmax, one per provider. |
| `votes` | `[31, 7]` | Two nonnegative integer vote counts for providers 1 and 2. Zero keeps continuous probabilities for that provider. |
| `confusion_bias` | `0.0` | Nonnegative logit boost for provider-specific wrong classes on difficult rows in the base panel. |
| `shared_matrix` | `null` | Nonnegative C × C destination weights indexed by true class then wrong class. The diagonal must be zero and positive rows are normalized. Null supplies no shared destinations. |
| `provider_matrices` | `null` | Three C × C destination matrices. Null makes all three providers use shared destinations. |
| `strength` | `0.0` | Per-report probability in [0, 1] of applying the swap when the chosen destination row has nonzero mass. |
| `deviation_mix` | `0.0` | Probability in [0, 1] of using provider-specific destinations for injected confusions. |

## Dataset reference

Scenario ID: `shared_confusion_panel`. The default configuration has 3 models and 10 classes. The benchmark reports `brier` as its primary metric. The provider columns are `provider_0`, `provider_1`, `provider_2`.

Additional generator.

This generator is available by explicit ID. Packaged reference banks cover the standard panel.

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/shared_confusion_panel.py) · [Scenario catalog](../scenarios.md)
