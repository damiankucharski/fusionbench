# Datasets & Storage

Every dataset in FusionBench is represented by a `Dataset` object pairing a **fitting split** and a **test split** of aligned class probabilities from multiple base models:

| Attribute | Shape / Type | Description |
| --- | --- | --- |
| `fit_preds`, `test_preds` | `(N, M, C)` float array | Predicted class probabilities for $N$ instances, $M$ base models, and $C$ classes ($\sum_c p_{i,m,c} = 1$). Binary tasks retain both channels `[P(Y=0), P(Y=1)]`. |
| `fit_y`, `test_y` | `(N,)` int array | Ground truth class indices in $\{0, \dots, C-1\}$. |
| `model_ids` | `list[str]` | Ordered identifiers for the $M$ base models along axis 1. |
| `fit_oracle`, `test_oracle` | `(N, C)` float array or `None` | Conditional class probabilities given each row of predictions under the split's distribution. Grouped scenarios compute these numerically. Use only for evaluation. |
| `meta` | `dict` | Scenario parameters, seeds, primary metric, and optional diagnostic group masks (e.g., `scene_id`, `region`, `environment`). |

Check each split's reference separately. A value of `None` means the reference is unavailable for that split. All 38 built-in generators supply both references at their defaults. Extreme settings in a grouped scenario can prevent a reliable numerical calculation. See [What the oracle knows](methodology.md#what-the-oracle-knows).

## Generating Deterministic Splits

Use `generate_dataset` to sample fresh paired splits with full control over sample size, seed, and scenario intervention parameters:

```python
import numpy as np
from fusionbench import generate_dataset

def make_correlated_bank(seed: int):
    return generate_dataset(
        "correlated",
        n_per_split=512,
        seed=seed,
        n_block=4,
        n_diverse=2,
        accuracy=0.75,
        corr=0.90,
    )

bank = make_correlated_bank(37)
np.testing.assert_array_equal(make_correlated_bank(37).fit_preds, bank.fit_preds)
assert bank.fit_preds.shape == (512, 6, 2)
print(bank.meta["effective_parameters"])
```

For a fixed generator revision and numerical environment, `(scenario_id, parameters, n_per_split, seed)` determines both splits. During development, record the exact revision alongside the package version. Stationary scenarios sample `fit` and `test` independently from the same distribution; shift scenarios (such as `environment_shortcut`, `cloned_shortcut`, and `rare_shortcut_noise`) configure distinct fit and test distributions. Many generators pair underlying random streams across intervention values at the same seed so that controlled comparisons share identical latent instances.

## Loading Packaged Offline References

Each of the 36 standard scenarios ships with a lightweight packaged offline reference dataset (128 fitting rows and 128 test rows at seed `1729`) for unit tests and implementation verification:

```python
from fusionbench import load_reference_dataset

bank = load_reference_dataset("similar_classes_38")
assert bank.fit_preds.shape == (128, 3, 10)
assert len(bank.test_y) == 128
print(bank.meta["reference_bank"], bank.meta["reference_sha256"])
```

!!! tip "Reference banks vs. repeated evaluation across seeds"
    Use packaged offline references to verify that two implementations match exactly on the same inputs. For empirical benchmarking and confidence intervals, always generate multiple independent draws via `generate_dataset` across fresh seeds. See [Reference Provenance](reference-provenance.md) for checksums and rebuild instructions.

## Saving and Reloading on Disk

Persist generated or real prediction banks in FusionBench's portable disk format (one `float32` array per base model per split, `int64` labels, and a JSON metadata manifest):

```python
from tempfile import TemporaryDirectory
import numpy as np
from fusionbench import generate_dataset, load_dataset, save_dataset

bank = generate_dataset("committee", seed=7, n_per_split=256, k=4)
with TemporaryDirectory() as directory:
    saved_dir = save_dataset(bank, directory)
    restored = load_dataset(saved_dir)
    assert restored.model_ids == bank.model_ids
    np.testing.assert_array_equal(restored.test_y, bank.test_y)
    np.testing.assert_array_equal(restored.test_preds, bank.test_preds.astype(np.float32))
```

The destination is `directory / bank.name`. Two seeds or two profiles can produce the same name. Give each run its own directory, for example `root / profile / str(seed)`. Saving to an existing bank raises `FileExistsError`. To replace that bank intentionally, pass `overwrite=True` to `save_dataset` or `--overwrite` to `fusionbench generate`.

The loader checks the declared reference files for both splits. For example, a dataset with noisy fit labels may retain only the test reference. Older local files with different reference availability on the two splits may need to be regenerated. Probabilities must be finite and in [0, 1], with row sums within `1e-5` of one before and after conversion to `float32`. If your models produce low-precision output, check the row sums in higher precision before constructing a dataset.

## Wrapping Predictions from Real Base Models

FusionBench's evaluators and baselines work identically on out-of-fold predictions from real classifiers (neural networks, gradient-boosted trees, random forests, etc.). Align instances by ID and classes by index, ensuring fitting predictions come from out-of-fold or held-out validation splits rather than in-sample training errors of the base models:

```python
import numpy as np
from fusionbench import Dataset

def build_real_bank(fit_by_model, fit_y, test_by_model, test_y, name="real_ensemble"):
    model_ids = list(fit_by_model)
    if set(model_ids) != set(test_by_model):
        raise ValueError("Fit and test splits must contain identical base models.")
    fit = np.stack([fit_by_model[m] for m in model_ids], axis=1)
    test = np.stack([test_by_model[m] for m in model_ids], axis=1)
    n_classes = fit.shape[-1]
    return Dataset(
        name=name,
        task="binary" if n_classes == 2 else "multiclass",
        n_classes=n_classes,
        model_ids=model_ids,
        fit_preds=fit,
        fit_y=np.asarray(fit_y),
        test_preds=test,
        test_y=np.asarray(test_y),
        meta={"primary_metric": "brier"},
    )
```

Banks built from real models set `fit_oracle = test_oracle = None` and integrate seamlessly with `evaluate_dataset`, `save_dataset`, and all built-in baselines.
