import numpy as np
import pytest

from fusionbench import get_scenario, load_dataset, save_dataset
from fusionbench.eval.sampling import sample_efficiency_bank
from fusionbench.interventions import paired_scene_layouts


@pytest.mark.parametrize(
    "scenario", ["grouped_rare_event", "shared_error_bloc", "rare_scene_specialist"]
)
def test_layouts_share_fit_scenes_and_an_independent_test_set(scenario):
    knobs = {"provider_order_seed": 41, "event_offset": 1.5}
    banks = paired_scene_layouts(
        scenario, [2, 4], fit_n=12, test_scenes=5, test_scene_size=3, seed=7, **knobs
    )
    source_x, source_y, latent = get_scenario(scenario, scene_size=6, **knobs).sample(
        24, np.random.default_rng([7, 0])
    )
    test_x, test_y, test_latent = get_scenario(scenario, scene_size=3, **knobs).sample(
        15, np.random.default_rng([7, 2])
    )
    for count, bank in banks.items():
        rows = np.arange(24).reshape(4, 6)[:count, : 12 // count].ravel()
        groups = bank.meta["evaluation_groups"]
        np.testing.assert_array_equal(bank.fit_preds, source_x[rows])
        np.testing.assert_array_equal(bank.fit_y, source_y[rows])
        np.testing.assert_array_equal(bank.test_preds, test_x)
        np.testing.assert_array_equal(bank.test_y, test_y)
        for field in ("scene_id", "specialist_region"):
            np.testing.assert_array_equal(groups["fit"][field], latent[field][rows])
            np.testing.assert_array_equal(
                groups["test"][field],
                test_latent[field] + 12 if field == "scene_id" else test_latent[field],
            )
        fit_ids = set(groups["fit"]["scene_id"])
        assert len(fit_ids) == count
        assert fit_ids.isdisjoint(groups["test"]["scene_id"])
        assert bank.meta["parameters"] == knobs
        assert bank.fit_oracle is bank.test_oracle is None
    assert banks[2].name != banks[4].name
    assert not np.shares_memory(banks[2].test_preds, banks[4].test_preds)
    other = paired_scene_layouts(
        scenario, [6], fit_n=12, test_scenes=5, test_scene_size=3, seed=7, **knobs
    )[6]
    np.testing.assert_array_equal(other.test_preds, test_x)
    assert (
        other.meta["evaluation_groups"]["test"]
        == banks[2].meta["evaluation_groups"]["test"]
    )


def test_scene_layout_provenance_round_trip_and_group_sampling(tmp_path):
    bank = paired_scene_layouts(
        "grouped_rare_event",
        [4, 2],
        fit_n=12,
        test_scenes=5,
        test_scene_size=2,
        seed=37,
    )[4]
    restored = load_dataset(save_dataset(bank, tmp_path))
    meta = restored.meta
    layout = meta["scene_layout"]
    replay = paired_scene_layouts(
        meta["scenario_id"],
        layout["fit_scene_counts"],
        fit_n=layout["fit_n"],
        test_scenes=layout["test_scenes"],
        test_scene_size=layout["test_scene_size"],
        seed=meta["seed"],
        **meta["parameters"],
    )[layout["fit_scenes"]]
    assert replay.meta == meta
    np.testing.assert_array_equal(replay.fit_preds, bank.fit_preds)
    partial = sample_efficiency_bank(restored, fit_n=7, test_n=5, seed=1)
    for split in ("fit", "test"):
        assert partial.meta["sampling"][f"{split}_n_complete_scenes"] == 2
        assert partial.meta["sampling"][f"{split}_n_partial_scenes"] == 1
    sub = sample_efficiency_bank(partial, fit_n=7, test_n=5, seed=2)
    for split in ("fit", "test"):
        assert sub.meta["sampling"][f"{split}_n_complete_scenes"] == 2
        assert sub.meta["sampling"][f"{split}_n_partial_scenes"] == 1


@pytest.mark.parametrize(
    ("counts", "kwargs"),
    [
        ([], {}),
        ([2, 2], {}),
        ([3], {}),
        ([9], {}),
        ([True], {}),
        ([1], {"seed": -1}),
        ([4], {"scene_size": 2}),
        ([4], {"test_scenes": 0}),
        ([4], {"test_scene_size": 0}),
    ],
)
def test_rejects_invalid_layouts(counts, kwargs):
    with pytest.raises(ValueError):
        paired_scene_layouts("shared_error_bloc", counts, fit_n=8, **kwargs)


def test_only_grouped_presets_support_scene_layouts():
    with pytest.raises(ValueError, match="paired scene layouts"):
        paired_scene_layouts("committee", [2], fit_n=8)
