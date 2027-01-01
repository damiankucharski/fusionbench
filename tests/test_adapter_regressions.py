"""Cross-check probability semantics, CSV round-trips and sweep grouping."""

from io import StringIO

import numpy as np
import pandas as pd
import pytest

from fusionbench import evaluate_dataset, generate_dataset, get_scenario
from fusionbench.eval.metrics import brier_score, expected_excess_brier
from fusionbench.eval.reliability import reliability_summary
from fusionbench.eval.sweep import reliability_sweep, sweep_table
from fusionbench.methods.okapi import OkapiIslandsMethod, OKAPIMethod


def test_classic_brier_uses_the_same_multiclass_probabilities_as_predict():
    pytest.importorskip("okapi")
    # Both providers put 45% on the target and disagree on the alternative.
    # Their componentwise MIN has mass 0.47 and needs normalization.
    y = np.arange(30) % 3
    pair = np.array([[0.45, 0.54, 0.01], [0.45, 0.01, 0.54]])
    x = np.stack([np.roll(pair, label, axis=1) for label in y])
    model = OKAPIMethod(
        fitness="brier",
        generations=1,
        n_restarts=1,
        n_seeds=12,
        seed=0,
        population_multiplier=1,
        tournament_size=2,
    ).fit(x, y, task="multiclass", n_classes=3)
    predicted = model.predict(x)
    assert model.n_models_used == 2
    expected = x.min(axis=1)
    expected /= expected.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(predicted, expected, atol=1e-12)
    loss = brier_score(y, predicted, 3)
    best_fitness = np.max(np.asarray(model.okapi.pareto_fitnesses)[:, 0])
    assert 2 * (1 - best_fitness) == pytest.approx(loss, abs=1e-12)


def test_reliability_ignores_only_real_errors_after_csv():
    scores = evaluate_dataset(generate_dataset("committee", n_per_split=128, seed=11))
    failed = scores.iloc[[0]].assign(method="failed", error="fit failed")
    rows = pd.concat([scores, failed], ignore_index=True)
    original = reliability_summary(rows)
    assert original["n_methods"].tolist() == [3]
    reloaded = pd.read_csv(StringIO(rows.to_csv(index=False)))
    pd.testing.assert_frame_equal(reliability_summary(reloaded), original)


def test_axis_form_preserves_all_noise_conditions():
    rows = reliability_sweep(
        get_scenario("threshold_asymmetry"),
        ["simple_average"],
        fit_ns=[64, 128],
        noises=[0.0, 0.15],
        n_per_split=128,
        seed=0,
    )
    expected = sweep_table(rows, ["label_noise", "fit_n"])
    assert len(expected) == 4
    for axis in ("fit_n", ["fit_n"], ("fit_n",)):
        pd.testing.assert_frame_equal(sweep_table(rows, axis), expected)


@pytest.mark.parametrize("method", [OKAPIMethod, OkapiIslandsMethod])
def test_single_provider_still_requires_one_label_per_row(method):
    pytest.importorskip("okapi")
    x = np.array([[[0.9, 0.1]], [[0.1, 0.9]]])
    with pytest.raises(ValueError, match="Expected 2 class labels"):
        method().fit(x, np.array([0]), task="binary", n_classes=2)
    with pytest.raises(ValueError, match="1D"):
        method().fit(x[:1], np.array(0), task="binary", n_classes=2)


def test_excess_brier_uses_the_same_normalization_as_the_report():
    from fusionbench.methods.averaging import SimpleAverage

    class ScaledAverage(SimpleAverage):
        name = "scaled"

        def predict(self, preds):
            return (1.0 + 1e-7) * super().predict(preds)

    bank = generate_dataset("committee", n_per_split=128, seed=11)
    rows = evaluate_dataset(bank, [SimpleAverage(), ScaledAverage()]).set_index(
        "method"
    )
    for metric in ("test_brier", "test_expected_excess_brier"):
        assert rows.loc["scaled", metric] == pytest.approx(
            rows.loc["simple_average", metric], abs=1e-12
        )
    with pytest.raises(ValueError, match="matching"):
        expected_excess_brier(bank.test_oracle[:1], bank.test_oracle)
