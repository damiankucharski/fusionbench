# gated_experts

A noisy selector reports the probability of a latent region. In each region one expert observes the label while the other predicts an independent distractor.

Standard panel `standard-v6` · group `context_routing` · `capability_probe`. Default bank has **3 providers** and **2 classes**. The suggested headline metric is `macro_f1`. Provider columns in order are `selector`, `expert_a`, `expert_b`.

## What this tests

Compare input-dependent routing with fixed weighting. Reduce selector accuracy to test routing under uncertain context.

## Oracle

Mix the expert probabilities row by row using the selector probability s, as (1 − s) × expert A + s × expert B.

Both `fit_oracle` and `test_oracle` contain probability arrays with one row per example and one column per class.

## Example draw

![Provider Brier scores and a diagnostic view for gated_experts](figures/gated_experts.png)

Default parameters, 4,096 generated rows per split, seed 1729. Left: empirical class-summed Brier loss for each provider on fit and test, plus the test loss of the untrained provider mean. Lower is better. Right: paired mean-fusion and oracle probabilities. The diagonal marks agreement. This is one draw for inspection.

```python
from fusionbench import generate_dataset

bank = generate_dataset("gated_experts", n_per_split=4_096, seed=1729)
print(bank.meta["effective_parameters"])
```

Load the fixed `reference-v1` bank offline with `load_reference_dataset("gated_experts")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional display name recorded on the generated dataset. |
| `acc_select` | `0.92` | Nominal accuracy of the region selector. |
| `acc_expert` | `0.9` | Nominal accuracy of each specialist in its own region. |

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/mixture.py) · [Scenario catalog](../scenarios.md)
