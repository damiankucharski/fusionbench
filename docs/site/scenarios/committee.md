# When independent models agree

Two models examine the same case. Each puts the chance of a positive result at 75%. Their average is 75%. Should the agreement make you more confident?

In this scenario it should. The generator first flips a fair coin to pick the label. Each model gets its own noisy reading of that label. A model is calibrated: among cases where it reports about 75%, roughly three quarters are positive. Given the label, the readings are independent. If the second model simply copied the first, hearing 75% twice would give you no extra evidence.

## How to combine two readings by hand

A probability of 75% gives **3 to 1 odds** for a positive result on this case: 0.75 divided by 0.25 is 3. Across the whole dataset the generator starts with **1 to 1 odds**. With this balanced starting point and independent readings, you can multiply the odds reported by the models. The **oracle** is the probability obtained using this known rule.

| First model | Second model | Simple average | Combined odds | Oracle probability |
| --- | --- | --- | --- | --- |
| 75% | 50% | 62.5% | 3 × 1 = 3 | 3 / (1 + 3) = **75%** |
| 75% | 75% | 75% | 3 × 3 = 9 | 9 / (1 + 9) = **90%** |
| 75% | 25% | 50% | 3 × ⅓ = 1 | 1 / (1 + 1) = **50%** |

These are illustrative readings. In the first row the second model has no preference. In the second it independently supports the same answer. In the third its evidence exactly cancels the first reading.

For any number of models, let each *pᵢ* be that model’s probability of a positive label on the same case. The simple average is the sum of those probabilities divided by the number of models. To compute the oracle, convert each probability to odds, multiply, and convert back:

**O = ∏ᵢ [pᵢ / (1 − pᵢ)]**

**P(positive given the reports) = O / (1 + O)**

## How often do the methods get the label right?

The default generator simulates ten models, each designed to classify about 75% of cases correctly on its own. For each of the 4,096 held-out cases below, each method predicts positive if its probability exceeds 50%. Accuracy counts how often that decision matches the observed label.

![Test accuracy: one model 75.85%, average of ten 98.39%, oracle using ten 98.46%.](figures/committee.png)

The first model got **3,107** labels right. Averaging the ten probabilities got **4,030** right. The oracle got **4,033** right. Most of the accuracy gain on this draw came from combining independent observations. The choice of fusion rule changed the total by only 3 correct answers. Accuracy also counts 75% and 90% as the same positive decision, which is why the table above compares probabilities separately.

## Reproduce the chart

```python
from fusionbench import generate_dataset

bank = generate_dataset("committee", k=10, accuracy=0.75,
                        n_per_split=4_096, seed=1729)
p = bank.test_preds[:, :, 1]  # One row per case, one column per model
for name, probability in [
    ("One model (m0)", p[:, 0]),
    ("Average of all models", p.mean(axis=1)),
    ("Oracle using all models", bank.test_oracle[:, 1]),
]:
    correct = ((probability > 0.5) == bank.test_y).sum()
    print(name, correct, "of", len(bank.test_y))
```

Try changing the number of models to two. At a 50% threshold the simple average and the oracle then agree on the class: both choose positive exactly when the two reports sum to more than one. They can still assign different probabilities, as the worked examples show.

## Generator parameters

Pass these keyword arguments to `generate_dataset`. The shared `n_per_split` and `seed` controls default to 50,000 rows per split and seed 0. `null` means `None` in Python.

| Parameter | Default | Effect |
| --- | --- | --- |
| `name` | `null` | Optional name for this dataset. |
| `k` | `10` | Number of providers (positive integer). |
| `accuracy` | `0.75` | Probability that an individual detector correctly identifies the binary condition it observes. Finite samples will vary. |

## Dataset reference

Scenario ID: `committee`. The default configuration has 10 models and 2 classes. The benchmark reports `macro_f1` as its primary metric. The provider columns are `m0`, `m1`, `m2`, `m3`, `m4`, `m5`, `m6`, `m7`, …, `m9`.

Standard panel `standard-v6` · group `evidence_calibration` · `capability_probe`, `reference`.

Load the fixed `reference-v1` bank offline with `load_reference_dataset("committee")`. It contains 128 fit and 128 test rows from seed 1729. See [reference provenance](../reference-provenance.md) for checksums and replay details.

[Generator source](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/committee.py) · [Scenario catalog](../scenarios.md)
