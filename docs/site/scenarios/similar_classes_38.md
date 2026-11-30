# When models confuse classes 3 and 8

Three models classify ten synthetic categories. For a true 3 the generator moves the strongest wrong-class score toward 8. For a true 8 it moves that score toward 3.

Consider a true 3 for which a model gives class 3 a probability of 0.45. Swapping the scores of two wrong classes leaves that 0.45 intact. It changes which alternative the model proposes. If all three models make 8 the plausible alternative, a fusion method can learn something from that pattern.

## Try it

Increase the share of provider-specific destinations. Look at errors for 3 and 8 separately because a change concentrated in two classes can be small in the overall score.

```python
from fusionbench import generate_dataset

bank = generate_dataset("similar_classes_38", n_per_split=4_096, seed=1729)
variant = generate_dataset("similar_classes_38", n_per_split=4_096, seed=1729, deviation_mix=1.0)

# First case in the modified dataset. Rows are models and columns are classes.
print(variant.test_preds[0].round(2))
print("Observed class:", variant.test_y[0])
```

## What happens on a sample of 4,096 cases?

![When models confuse classes 3 and 8. Provider scores and the scenario diagnostic.](figures/similar_classes_38.png)

On the left, the dots and crosses show how well each model predicted the labels on the fitting and test examples. Lower scores are better (class-summed Brier loss). The dashed line gives the test score for the simple average of the models.

On the right, pick a row for a true class. Read across to see which classes the average prediction chose for those cases. Entries off the diagonal are mistakes.

The sample uses the default settings and seed 1729.

## How the generator works

Three providers classify ten synthetic classes. On affected rows, classes 3 and 8 share each other as the injected destination at defaults. This uses simulated reports with no images.

No provider-conditioned oracle is exposed. The injected confusion matrix specifies one mechanism, while the observed scores also depend on difficulty, shared noise, temperature and voting.

The dataset stores `None` in `fit_oracle` and `test_oracle`. Use the held-out labels to score your method.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional name for this dataset. |
| `deviation_mix` | `0.0` | Probability in [0, 1] of using provider-specific destinations for injected confusions. |

## Dataset reference

Scenario ID: `similar_classes_38`. The default configuration has 3 models and 10 classes. The benchmark reports `brier` as its primary metric. The provider columns are `provider_0`, `provider_1`, `provider_2`.

Standard panel `standard-v6` · group `error_dependence` · `operational_stress`.

Load the fixed `reference-v2` bank offline with `load_reference_dataset("similar_classes_38")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/shared_confusion_panel.py) · [Scenario catalog](../scenarios.md)
