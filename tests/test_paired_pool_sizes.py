import numpy as np
import pytest

from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.interventions import duplicate_provider, paired_pool_sizes


@pytest.mark.parametrize("scenario", ["committee", "needle"])
def test_clones_keep_reported_oracle_support(scenario):
    original = generate_dataset(scenario, n_per_split=32)
    cloned = duplicate_provider(duplicate_provider(original, copies=10))
    expected = original.meta.get("oracle_n_models", original.n_models)
    result = evaluate_dataset(cloned, methods=[])
    assert result.n_models_used.item() == expected
    assert result.n_models_total.item() == original.n_models + 11


@pytest.mark.parametrize(
    "scenario", ["committee", "multiclass_committee", "needle", "deadweight"]
)
def test_nested_provider_pools_keep_observations(scenario):
    banks = paired_pool_sizes(scenario, [3, 6], seed=42, n_per_split=128)
    for split in ["fit", "test"]:
        small, large = banks[3], banks[6]
        x, wide = getattr(small, split + "_preds"), getattr(large, split + "_preds")
        np.testing.assert_array_equal(x, wide[:, : small.n_models])
        np.testing.assert_array_equal(
            getattr(small, split + "_y"), getattr(large, split + "_y")
        )
        cloned = duplicate_provider(small, provider=1, copies=2)
        expanded = getattr(cloned, split + "_preds")
        np.testing.assert_array_equal(expanded[:, -1], x[:, 1])
        np.testing.assert_array_equal(expanded[:, -2], x[:, 1])
        np.testing.assert_array_equal(
            getattr(cloned, split + "_oracle"), getattr(small, split + "_oracle")
        )
        if scenario in ("needle", "deadweight"):
            np.testing.assert_array_equal(
                getattr(small, split + "_oracle"), getattr(large, split + "_oracle")
            )
