# shared_confusion_panel

Extend the multiclass provider panel with controlled class-to-class confusions by swapping two incorrect class scores. A shared matrix gives common destinations and optional provider matrices add deviations.

Additional generator. Default bank has **3 providers** and **10 classes**. The suggested headline metric is `brier`. Provider columns in order are `provider_0`, `provider_1`, `provider_2`.

## What this tests

Specify classes whose errors are related across providers and test cross-class correction. The default strength of zero is the no-injection control. Set a nonzero strength and a populated destination matrix to activate the mechanism.

## Oracle

No analytic posterior is exposed. The destination matrices define injected confusions in the generator, and do not by themselves determine the posterior given the reports.

Both `fit_oracle` and `test_oracle` are `None`.

## Example draw

![Provider Brier scores and a diagnostic view for shared_confusion_panel](figures/shared_confusion_panel.png)

Default parameters, 4,096 generated rows per split, seed 1729. Left: empirical class-summed Brier loss for each provider on fit and test, plus the test loss of the untrained provider mean. Lower is better. Right: test confusion matrix for the provider mean, normalized within each true class. This is one draw for inspection.

```python
from fusionbench import generate_dataset

bank = generate_dataset("shared_confusion_panel", n_per_split=4_096, seed=1729)
print(bank.meta["effective_parameters"])
```

This generator is available by explicit ID. Packaged reference banks cover the standard panel.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional display name recorded on the generated dataset. |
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

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/shared_confusion_panel.py) · [Scenario catalog](../scenarios.md)
