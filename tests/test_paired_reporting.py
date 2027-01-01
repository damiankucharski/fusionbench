"""Ranking and plotting checks for repeated, possibly incomplete draws."""

import pandas as pd
import pytest

from fusionbench.eval.reliability import reliability_summary
from fusionbench.eval.report import regret_matrix, save_report, winners
from fusionbench.eval.sweep import sample_efficiency_sweep, save_sweep, sweep_table


@pytest.fixture
def scores():
    # A has the best single draw. B has the lower average loss.
    return pd.DataFrame(
        {
            "scenario": "fixed",
            "fit_n": 16,
            "data_seed": [1, 1, 2, 2],
            "method": ["a", "b", "a", "b"],
            "primary_metric": "brier",
            "test_brier": [0.1, 0.3, 0.9, 0.5],
            "regret": [0.0, 0.2, 0.8, 0.4],
            "expected_winner": [False, True, False, True],
            "error": "",
        }
    )


def test_rank_means_within_each_condition_and_use_same_scores_in_files(
    scores, tmp_path
):
    other = scores.assign(fit_n=32, test_brier=[0.1, 0.4, 0.2, 0.5])
    rows = pd.concat([scores, other])  # repeated dataframe indices are harmless
    result = winners(rows)
    pd.testing.assert_frame_equal(result, winners(rows.iloc[::-1]))
    assert result.fit_n.tolist() == [16, 32]
    assert result.best_method.tolist() == ["b", "a"]
    assert result.best_test_score.tolist() == pytest.approx([0.4, 0.15])
    assert result.best_regret.iloc[0] == pytest.approx(0.3)
    assert result.expected_winners.tolist() == ["b", "b"]
    save_report(rows, tmp_path)
    assert pd.read_csv(tmp_path / "winners.csv").best_method.tolist() == ["b", "a"]
    assert len(pd.read_csv(tmp_path / "results.csv")) == 8
    report = (tmp_path / "report.md").read_text()
    assert report.count("\n| a ") == 2


@pytest.mark.parametrize("failure", ["error", "missing", "nan", "infinite"])
def test_failed_draw_cannot_improve_rank(scores, failure):
    if failure == "error":
        scores.loc[2, "error"] = "fit failed"
    elif failure == "missing":
        scores = scores.drop(2)
    else:
        scores.loc[2, "test_brier"] = (
            float("nan") if failure == "nan" else -float("inf")
        )
    assert winners(scores).best_method.item() == "b"
    table = sweep_table(scores, "fit_n")
    assert pd.isna(table.loc[16, "a"])
    assert table.loc[16, "b"] == pytest.approx(0.4)
    if failure in ("error", "missing"):
        assert "a" not in regret_matrix(scores).columns


def test_repeated_draws_need_seed_identity(scores):
    for invalid in [scores.drop(columns="data_seed"), scores.assign(data_seed=1)]:
        with pytest.raises(ValueError, match="data_seed"):
            winners(invalid)
        with pytest.raises(ValueError, match="data_seed"):
            sweep_table(invalid, "fit_n")
    with pytest.raises(ValueError, match="one draw"):
        reliability_summary(scores)


def test_ties_use_method_name_independently_of_order(scores):
    tied = scores.assign(test_brier=0.25)
    assert (
        winners(tied).best_method.item()
        == winners(tied.iloc[::-1]).best_method.item()
        == "a"
    )


def test_mixed_scenarios_keep_separate_metrics_in_table_and_plot(tmp_path):
    rows = sample_efficiency_sweep(
        ["committee", "native_switch"],
        ["simple_average"],
        fit_ns=[16, 32],
        test_n=64,
        seeds=[0, 1],
    )
    table = sweep_table(rows, "fit_n")
    pd.testing.assert_frame_equal(table, sweep_table(rows.iloc[::-1], "fit_n"))
    assert table.index.names == ["scenario", "primary_metric", "fit_n"]
    assert len(table) == 4
    for (scenario, metric, size), cell in rows.groupby(table.index.names):
        expected = cell.loc[cell.method == "simple_average", "test_" + metric].mean()
        assert table.loc[(scenario, metric, size), "simple_average"] == pytest.approx(
            expected
        )
    save_sweep(rows, "fit_n", tmp_path)
    assert (tmp_path / "sweep_by_fit_n.png").stat().st_size > 0


def test_same_seed_with_mismatched_bank_is_not_paired(scores):
    mismatch = scores.assign(data_sha256=["one", "other", "two", "two"])
    with pytest.raises(ValueError, match="identical input data"):
        winners(mismatch)
    with pytest.raises(ValueError, match="identical input data"):
        sweep_table(mismatch, "fit_n")
    with pytest.raises(ValueError, match="identical input data"):
        reliability_summary(mismatch.iloc[:2])


def test_all_failed_sweep_reports_diagnostic_and_fails(tmp_path, monkeypatch):
    from fusionbench.cli import main
    from fusionbench.methods.averaging import SimpleAverage

    def fail(*args, **kwargs):
        raise ValueError("failure during sweep")

    monkeypatch.setattr(SimpleAverage, "fit", fail)
    with pytest.raises(SystemExit, match="failure during sweep"):
        main(
            [
                "sweep",
                "--kind",
                "sample_efficiency",
                "--scenario",
                "committee",
                "--n",
                "32",
                "--fit-ns",
                "16",
                "--methods",
                "simple_average",
                "--out",
                str(tmp_path),
            ]
        )
    raw = pd.read_csv(tmp_path / "sweep_raw.csv")
    assert (
        "failure during sweep"
        in raw.loc[raw.method == "simple_average", "error"].item()
    )
    assert pd.read_csv(tmp_path / "sweep_by_fit_n.csv").simple_average.isna().all()
