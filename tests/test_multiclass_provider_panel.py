"""Contracts for the label-first, paired continuous/finite-vote provider panel."""

import json
from importlib.resources import files

import numpy as np
import pytest

from fusionbench import generate_dataset, get_scenario, list_scenarios, load_dataset
from fusionbench.cli import main
from fusionbench.scenarios.registry import STANDARD_SCENARIOS
from fusionbench.transfer import load_preset

PANEL = "multiclass_provider_panel"


def draw(seed=641, rows=80, **params):
    return get_scenario(PANEL, **params).sample(rows, np.random.default_rng(seed))


@pytest.mark.parametrize("classes", [3, 10])
def test_paired_voting_preserves_both_splits_and_other_providers(classes):
    params = {"seed": 227, "n_per_split": 79, "n_classes": classes}
    voted = generate_dataset(PANEL, **params)
    continuous = generate_dataset(PANEL, **params, votes=(0, 0))
    one_voted = generate_dataset(PANEL, **params, votes=(0, 7))
    assert voted.model_ids == ["provider_0", "provider_1", "provider_2"]
    for ds in [voted, continuous, one_voted]:
        panel = get_scenario(PANEL, **ds.meta["parameters"])
        for split in ("fit", "test"):
            predictions = getattr(ds, split + "_preds")
            posterior = getattr(ds, split + "_oracle")
            np.testing.assert_allclose(posterior.sum(axis=1), 1.0, atol=1e-14, rtol=0)
            np.testing.assert_allclose(
                panel.bayes_oracle(predictions[::5], {}), posterior[::5]
            )
    for split in ("fit", "test"):
        x = getattr(voted, split + "_preds")
        soft = getattr(continuous, split + "_preds")
        one = getattr(one_voted, split + "_preds")
        np.testing.assert_array_equal(
            getattr(voted, split + "_y"), getattr(continuous, split + "_y")
        )
        np.testing.assert_array_equal(x[:, 0], soft[:, 0])
        np.testing.assert_array_equal(soft[:, 1], one[:, 1])
        np.testing.assert_array_equal(x[:, 2], one[:, 2])
        assert x.shape == (79, 3, classes)
        assert np.all(soft > 0) and np.any(x[:, 1:] == 0)
        np.testing.assert_allclose(x.sum(axis=2), 1, atol=1e-14)
        for j, votes in [(1, 31), (2, 7)]:
            counts = x[:, j] * votes
            np.testing.assert_allclose(counts, np.rint(counts), rtol=0, atol=1e-13)
            np.testing.assert_array_equal(np.rint(counts).sum(axis=1), votes)


def test_bias_only_changes_difficult_rows():
    default, y, info = draw()
    altered, y2, info2 = draw(confusion_bias=3.0)
    hard = info["hard"]
    np.testing.assert_array_equal(y, y2)
    np.testing.assert_array_equal(hard, info2["hard"])
    np.testing.assert_array_equal(default[~hard], altered[~hard])
    assert np.any(default[hard] != altered[hard])


@pytest.mark.parametrize("votes", [(0, 0), (0, 7), (31, 7)])
def test_private_reports_at_zero_concentration_are_uninformative(votes):
    s = get_scenario(PANEL, votes=votes, concentration=0)
    data = s.build(23, seed=7)
    permuted = data.test_preds.copy()
    permuted[:, 1:] = permuted[::-1, 1:].copy()
    np.testing.assert_allclose(
        s.bayes_oracle(permuted, {}), data.test_oracle, atol=1e-14
    )


def test_wrong_grid_is_rejected_and_large_concentration_approaches_direct_votes():
    params = {"n_classes": 3, "votes": (1, 2), "separation": 2.5}
    limit = get_scenario(PANEL, concentration=None, **params)
    finite = get_scenario(PANEL, concentration=1e16, **params)
    p = np.array([[[0.55, 0.30, 0.15], [1, 0, 0], [0, 0.5, 0.5]]])
    np.testing.assert_allclose(
        finite.bayes_oracle(p, {}), limit.bayes_oracle(p, {}), atol=1e-13, rtol=0
    )
    p[:, 2] = [0, 0.6, 0.4]
    with pytest.raises(ValueError, match="frequencies"):
        finite.bayes_oracle(p, {})


def test_registry_cli_and_reference_inventories(tmp_path):
    assert PANEL in list_scenarios() and PANEL not in STANDARD_SCENARIOS
    source = files("fusionbench").joinpath("data", "reference-v8", "manifest.json")
    archived = json.loads(source.read_bytes())["banks"]
    assert len(archived) == 36 and set(archived) == set(STANDARD_SCENARIOS)
    assert tuple(load_preset("standard-v8")["scenarios"]) == tuple(STANDARD_SCENARIOS)
    main(
        [
            "generate",
            "--scenarios",
            PANEL,
            "--n",
            "16",
            "--seed",
            "51",
            "--out",
            str(tmp_path),
            "--param",
            "n_classes=3",
            "--param",
            "votes=[0,7]",
            "--param",
            "confusion_bias=3",
        ]
    )
    (path,) = tmp_path.iterdir()
    ds = load_dataset(path)
    assert ds.meta["scenario_id"] == PANEL and ds.meta["parameters"]["votes"] == [0, 7]
    assert ds.test_preds.shape == (16, 3, 3) and ds.test_oracle.shape == (16, 3)


@pytest.mark.parametrize(
    "opts",
    [
        {"n_classes": 2},
        {"n_classes": 3.5},
        {"separation": -1},
        {"separation": True},
        {"hard_fraction": 1.1},
        {"hard_scale": -0.1},
        {"shared_error": 0.65},
        {"concentration": -1},
        {"concentration": np.inf},
        {"concentration": None, "votes": (0, 7)},
        {"concentration": 1e16, "votes": (0, 0)},
        {"votes": (2**23 + 1, 1)},
        {"strengths": (1, 2)},
        {"strengths": (-1, 1, 1)},
        {"temperatures": (1.0, 0.0, 1.0)},
        {"votes": (0, 7.2)},
        {"votes": (0, -7)},
        {"votes": (True, 7)},
        {"confusion_bias": np.inf},
    ],
)
def test_invalid_controls_raise_before_sampling(opts):
    with pytest.raises((TypeError, ValueError)):
        get_scenario(PANEL, **opts)
