# Can selection overfit even when the splits are balanced?

Eight models report binary scores. Both splits balance labels and evidence strengths by construction. One provider can receive extra weight in the rule that generates the label.

If the mean report is 0.50, provider 0 reports 0.85 and specialization is 0.25, the true event probability is **0.5875**. With specialization at zero the mean itself is exactly right.

## Try it

Set specialization to zero and vary the fit size. Any improvement over the mean on the fitting rows then has a known explanation to check against fresh test rows.

```python
from fusionbench import generate_dataset

bank = generate_dataset("stratified_pool", n_per_split=4_096, seed=1729)
variant = generate_dataset("stratified_pool", n_per_split=4_096, seed=1729, specialization=0.0)

# First case in the modified dataset. Rows are models and columns are classes.
print(variant.test_preds[0].round(2))
print("Observed class:", variant.test_y[0])
```

## What happens on a sample of 4,096 cases?

![Can selection overfit even when the splits are balanced?. Provider scores and the scenario diagnostic.](figures/stratified_pool.png)

On the left, the dots and crosses show how well each model predicted the labels on the fitting and test examples. Lower scores are better (class-summed Brier loss). The dashed line gives the test score for the simple average of the models.

On the right, find the average model prediction on the horizontal axis. The vertical axis gives the positive probability from the known generation rule (the oracle). Above the diagonal, the average was too low. Darker cells contain more test cases.

The sample uses the default settings and seed 1729.

## How the generator works

Eight symmetric providers report one of two evidence strengths. Fit and test both stratify by strength and observed label. Provider 0 can contribute extra signal beyond the mean.

Interpolate the mean of all eight reports with provider 0 using specialization. The generator exposes the full finite support.

The generator records this reference probability for every class and example in `fit_oracle` and `test_oracle`. Use it to evaluate your fusion rule after fitting.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional name for this dataset. |
| `specialization` | `0.25` | Mixture weight in [0, 1] on provider 0. The remainder goes to the provider mean. |

## Dataset reference

Scenario ID: `stratified_pool`. The default configuration has 8 models and 2 classes. The benchmark reports `brier` as its primary metric. The provider columns are `provider_0`, `provider_1`, `provider_2`, `provider_3`, `provider_4`, `provider_5`, `provider_6`, `provider_7`.

Standard panel `standard-v6` · group `pool_selection` · `operational_stress`, `reference`.

Load the fixed `reference-v5` bank offline with `load_reference_dataset("stratified_pool")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/stratified_pool.py) · [Scenario catalog](../scenarios.md)
