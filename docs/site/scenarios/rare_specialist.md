# rare_specialist

A stable generalist, a regional specialist and a noisy routing cue report binary scores. The specialist is at chance outside its region.

Standard panel `standard-v6` · group `context_routing` · `capability_probe`, `operational_stress`. Default bank has **3 providers** and **2 classes**. The suggested headline metric is `brier`. Provider columns in order are `generalist`, `specialist`, `routing_cue`.

## What this tests

Test a method’s ability to use a specialist whose gain is diluted in a global ranking. Change regional prevalence and cue accuracy independently.

## Oracle

Sum the binary vote likelihoods over the unobserved region using the observed cue.

Both `fit_oracle` and `test_oracle` contain probability arrays with one row per example and one column per class.

## Example draw

![Provider Brier scores and a diagnostic view for rare_specialist](figures/rare_specialist.png)

Default parameters, 4,096 generated rows per split, seed 1729. Left: empirical class-summed Brier loss for each provider on fit and test, plus the test loss of the untrained provider mean. Lower is better. Right: paired mean-fusion and oracle probabilities. The diagonal marks agreement. This is one draw for inspection.

```python
from fusionbench import generate_dataset

bank = generate_dataset("rare_specialist", n_per_split=4_096, seed=1729)
print(bank.meta["effective_parameters"])
```

Load the fixed `reference-v3` bank offline with `load_reference_dataset("rare_specialist")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional display name recorded on the generated dataset. |
| `region_prevalence` | `0.1` | Fraction of rows from the specialist region, in [0, 1]. |
| `specialist_gain` | `0.4` | Specialist accuracy above chance in its region, in [0, 0.5]. |
| `cue_accuracy` | `0.85` | Accuracy of the binary region cue, in [0.5, 1]. |
| `generalist_accuracy` | `0.75` | Accuracy of the generalist in either region, in [0.5, 1]. |

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/rare_specialist.py) · [Scenario catalog](../scenarios.md)
