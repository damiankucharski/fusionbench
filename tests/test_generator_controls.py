"""A reported experimental condition must correspond to the law that was sampled."""

import numpy as np
import pytest
from scipy.special import ndtri

from fusionbench import generate_dataset, get_scenario
from fusionbench.eval.sweep import competence_sweep, optimism_sweep
from fusionbench.eval.transfer_grid import development, iter_test_conditions
from fusionbench.scenarios.calibrated import acc_to_strength, mc_strength
from fusionbench.scenarios.registry import BUILTIN_IDS, SCENARIOS


@pytest.mark.parametrize("name", BUILTIN_IDS)
def test_direct_constructors_reject_unknown_controls_and_keep_display_names(name):
    cls = SCENARIOS[name]
    with pytest.raises(TypeError, match="unrecognized_control"):
        cls(unrecognized_control=0.1)
    assert cls(name="custom_display_name").name == "custom_display_name"


@pytest.mark.parametrize(
    "name",
    ["native_switch", "environment_shortcut", "compositional_switch", "gated_experts"],
)
def test_competence_cannot_vary_a_nonexistent_control(name):
    with pytest.raises(TypeError, match="accuracy"):
        SCENARIOS[name](accuracy=0.6)
    with pytest.raises(ValueError, match="accuracy"):
        competence_sweep(
            SCENARIOS[name], ["simple_average"], accuracies=[0.6, 0.95], n_per_split=128
        )


def test_registered_class_keeps_the_same_id_across_real_competence_changes():
    results = competence_sweep(
        SCENARIOS["committee"],
        ["simple_average"],
        k=2,
        accuracies=[0.5, 0.95],
        n_per_split=128,
        seed=13,
    )
    scores = results[results.method == "simple_average"]
    assert set(scores.scenario_id) == {"committee"}
    assert set(scores.data_seed) == {13}
    assert list(scores.accuracy) == [0.5, 0.95]
    assert scores.test_brier.iloc[0] == 0.5
    assert scores.test_brier.iloc[1] < scores.test_brier.iloc[0]


def test_competence_validates_the_whole_grid_before_fitting(monkeypatch):
    def unexpected_fit(*args, **kwargs):
        pytest.fail("A bad grid must fail before fitting the first candidate")

    monkeypatch.setattr("fusionbench.eval.sweep.evaluate_dataset", unexpected_fit)
    with pytest.raises(ValueError, match="accuracy"):
        competence_sweep("committee", [], accuracies=[0.7, 0.15], n_per_split=12)
    with pytest.raises(ValueError, match="n_goood"):
        competence_sweep("needle", [], accuracies=[0.7], n_goood=1)


@pytest.mark.parametrize("spec", ["native_switch", SCENARIOS["native_switch"]])
def test_transfer_validates_both_domains(spec):
    unknown = {"accuracy": 0.9}
    with pytest.raises(ValueError, match="accuracy"):
        development(spec, 0, 10, scenario_kwargs=unknown)
    with pytest.raises(ValueError, match="accuracy"):
        list(
            iter_test_conditions(
                spec, 0, 10, modes="canonical_shift", canonical_shift=unknown
            )
        )


@pytest.mark.parametrize("delta", [-0.1, 1.01, np.nan, True])
def test_optimism_cannot_ignore_invalid_mixture_fractions(delta):
    with pytest.raises(ValueError, match="delta"):
        optimism_sweep(get_scenario("committee"), [], deltas=[delta], n_per_split=8)


@pytest.mark.parametrize(
    "name,key,value",
    [
        ("committee", "accuracy", 0.499),
        ("committee", "k", 0),
        ("deadweight", "n_bad", -1),
        ("needle", "n_good", -1),
        ("needle", "n_bad", 1.5),
        ("needle", "n_good", np.bool_(True)),
        ("correlated", "n_block", 1.5),
        ("correlated", "accuracy", 1.1),
        ("correlated", "corr", True),
        ("saturated", "accuracy", 1.0),
        ("multiclass_committee", "n_classes", 1),
        ("miscalibration", "accuracy", 0.1),
        ("gated_experts", "acc_expert", 0.2),
        ("hardveto", "acc_veto", 1.0),
        ("compound", "rep", 0),
        ("hardrescue", "n_detect", 0),
        ("weakest_link", "m", False),
        ("parity", "accuracy", 0.2),
    ],
)
def test_invalid_generator_controls_fail_at_construction(name, key, value):
    with pytest.raises(ValueError, match=key):
        get_scenario(name, **{key: value})


def test_noise_only_pool_has_a_constant_oracle():
    ds = generate_dataset("needle", n_good=0, n_bad=4, seed=12, n_per_split=128)
    assert ds.meta["oracle_n_models"] == 0
    np.testing.assert_array_equal(ds.test_oracle, 0.5)
    with pytest.raises(ValueError, match="at least one provider"):
        get_scenario("needle", n_good=0, n_bad=0)


@pytest.mark.parametrize(
    "name", ["committee", "multiclass_committee", "saturated", "correlated"]
)
def test_zero_separation_gives_uniform_posterior(name):
    ds = generate_dataset(name, accuracy=0.5, seed=7, n_per_split=128)
    np.testing.assert_allclose(ds.test_oracle, 1 / ds.n_classes)


@pytest.mark.parametrize("accuracy", [0.5000001, 0.9999, np.nextafter(1.0, 0.0)])
def test_extreme_valid_accuracies_keep_the_requested_separation(accuracy):
    expected = ndtri(accuracy)
    assert acc_to_strength(accuracy) == pytest.approx(expected, rel=1e-12, abs=1e-17)
    assert mc_strength(accuracy, 5) == pytest.approx(
        expected * (1 + 0.35 * np.log(5)), rel=1e-12, abs=1e-17
    )
