# Combining smooth probabilities with vote counts

Three models classify the same cases, but they report their answers differently. One returns continuous probabilities and the other two can report fractions from a finite vote.

A seven-vote model can report zero votes for a class that a continuous model gives a small positive probability. That difference can come from rounding through sampling even when both start with similar evidence.

## Try it

Turn voting off and on at a fixed seed. This isolates the effect of limited reporting precision from changes in the underlying examples.

```python
from fusionbench import generate_dataset

bank = generate_dataset("multiclass_provider_panel", n_per_split=4_096, seed=1729)
variant = generate_dataset("multiclass_provider_panel", n_per_split=4_096, seed=1729, votes=[0, 0])

# First case in the modified dataset. Rows are models and columns are classes.
print(variant.test_preds[0].round(2))
print("Observed class:", variant.test_y[0])
```

## What happens on a sample of 4,096 cases?

![Combining smooth probabilities with vote counts. Provider scores and the scenario diagnostic.](figures/multiclass_provider_panel.png)

On the left, the dots and crosses show how well each model predicted the labels on the fitting and test examples. Lower scores are better (class-summed Brier loss). The dashed line gives the test score for the simple average of the models.

On the right, pick a row for a true class. Read across to see which classes the average prediction chose for those cases. Entries off the diagonal are mistakes.

The sample uses the default settings and seed 1729.

## How the generator works

Three providers combine shared and private class-logit noise with a true-class boost that weakens on hard examples. Providers differ in signal strength, temperature and vote resolution.

No analytic posterior is exposed. The latent difficulty and vote draws affect the observed distributions and would need to be integrated for a report-conditioned oracle.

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

## Dataset reference

Scenario ID: `multiclass_provider_panel`. The default configuration has 3 models and 10 classes. The benchmark reports `brier` as its primary metric. The provider columns are `provider_0`, `provider_1`, `provider_2`.

Additional generator.

This generator is available by explicit ID. Packaged reference banks cover the standard panel.

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/multiclass_provider_panel.py) · [Scenario catalog](../scenarios.md)
