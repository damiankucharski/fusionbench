# similar_classes_38

Three providers classify ten synthetic classes. On affected rows, classes 3 and 8 share each other as the injected destination at defaults. This uses simulated reports with no images.

Standard panel `standard-v6` · group `error_dependence` · `operational_stress`. Default bank has **3 providers** and **10 classes**. The suggested headline metric is `brier`. Provider columns in order are `provider_0`, `provider_1`, `provider_2`.

## What this tests

Test cross-class correction on shared confusion. Increase deviation_mix to replace some shared destinations with provider-specific ones and check whether corrections still transfer.

## Oracle

No provider-conditioned oracle is exposed. The injected confusion matrix specifies one mechanism, while the observed scores also depend on difficulty, shared noise, temperature and voting.

Both `fit_oracle` and `test_oracle` are `None`.

## Example draw

![Provider Brier scores and a diagnostic view for similar_classes_38](figures/similar_classes_38.png)

Default parameters, 4,096 generated rows per split, seed 1729. Left: empirical class-summed Brier loss for each provider on fit and test, plus the test loss of the untrained provider mean. Lower is better. Right: test confusion matrix for the provider mean, normalized within each true class. This is one draw for inspection.

```python
from fusionbench import generate_dataset

bank = generate_dataset("similar_classes_38", n_per_split=4_096, seed=1729)
print(bank.meta["effective_parameters"])
```

Load the fixed `reference-v2` bank offline with `load_reference_dataset("similar_classes_38")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional display name recorded on the generated dataset. |
| `deviation_mix` | `0.0` | Probability in [0, 1] of using provider-specific destinations for injected confusions. |

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/shared_confusion_panel.py) · [Scenario catalog](../scenarios.md)
