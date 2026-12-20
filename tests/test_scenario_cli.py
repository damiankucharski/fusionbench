import numpy as np
import pytest

from fusionbench.cli import main


def test_generate_cli_matches_public_api(tmp_path):
    from fusionbench import generate_dataset, load_dataset

    main(
        [
            "generate",
            "--scenarios",
            "committee",
            "--n",
            "30",
            "--seed",
            "18",
            "--param",
            "k=3",
            "--param",
            "accuracy=0.81",
            "--out",
            str(tmp_path),
        ]
    )
    (path,) = tmp_path.iterdir()
    generated = generate_dataset(
        "committee", n_per_split=30, seed=18, k=3, accuracy=0.81
    )
    saved = load_dataset(path)
    assert generated.meta == saved.meta
    assert saved.meta["scenario_id"] == "committee"
    np.testing.assert_array_equal(
        saved.test_preds, generated.test_preds.astype(np.float32)
    )
    np.testing.assert_array_equal(saved.test_y, generated.test_y)


@pytest.mark.parametrize(
    "extra",
    [
        ["--param", "accuracy=bad"],
        ["--param", "k=2", "--param", "k=3"],
        ["--param", "misspelled=2"],
    ],
)
def test_bad_cli_parameters_fail_before_writing(tmp_path, extra):
    with pytest.raises(SystemExit):
        main(
            [
                "generate",
                "--scenarios",
                "committee",
                "--n",
                "8",
                "--out",
                str(tmp_path),
                *extra,
            ]
        )
    assert not list(tmp_path.iterdir())


def test_discovery_can_list_extensions_with_required_parameters(monkeypatch, capsys):
    from fusionbench import register_scenario
    from fusionbench.cli import _scenarios, cmd_list
    from fusionbench.scenarios.committee import Committee
    from fusionbench.scenarios.registry import SCENARIOS, default_suite

    class CustomCommittee(Committee):
        def __init__(self, required_k):
            super().__init__(k=required_k)

    monkeypatch.setattr("fusionbench.cli.FACTORIES", {})
    register_scenario("custom_committee", CustomCommittee)
    try:
        cmd_list(None)
        assert "custom_committee" in capsys.readouterr().out
        assert len(default_suite()) == len(_scenarios(None)) == 36
        assert _scenarios(["custom_committee"], [("required_k", 3)])[0].k == 3
    finally:
        del SCENARIOS["custom_committee"]


def test_explicit_okapi_request_requires_installed_method(monkeypatch, tmp_path):
    from fusionbench.methods.registry import FACTORIES

    monkeypatch.setattr(FACTORIES["okapi"], "available", classmethod(lambda cls: False))
    with pytest.raises(SystemExit, match="okapi"):
        main(["run", "--methods", "okapi", "--out", str(tmp_path)])
    assert not list(tmp_path.iterdir())


def test_incompatible_islands_version_is_unavailable(monkeypatch, tmp_path):
    import sys
    from types import SimpleNamespace

    from fusionbench.methods.okapi import OkapiIslandsMethod

    legacy = SimpleNamespace(HeterogeneousIslandOkapi=object)
    monkeypatch.setitem(sys.modules, "okapi", legacy)
    assert not OkapiIslandsMethod.available()
    with pytest.raises(SystemExit, match="uv sync --locked --group okapi"):
        main(["run", "--methods", "okapi_islands", "--out", str(tmp_path)])
    assert not list(tmp_path.iterdir())


def test_run_signals_a_failed_method_after_saving_the_report(monkeypatch, tmp_path):
    import pandas as pd

    from fusionbench.methods.okapi import OkapiIslandsMethod

    def fail_fit(self, *args, **kwargs):
        raise RuntimeError("incompatible OKAPI")

    monkeypatch.setattr(OkapiIslandsMethod, "available", classmethod(lambda cls: True))
    monkeypatch.setattr(OkapiIslandsMethod, "fit", fail_fit)
    with pytest.raises(SystemExit, match="incompatible OKAPI"):
        main(
            [
                "run",
                "--scenarios",
                "committee",
                "--n",
                "128",
                "--methods",
                "okapi_islands",
                "--out",
                str(tmp_path),
            ]
        )
    rows = pd.read_csv(tmp_path / "results.csv").set_index("method")
    assert "incompatible OKAPI" in rows.loc["okapi_islands", "error"]
    references = rows.loc[["simple_average", "top_n", "stacking_lr"]]
    assert np.isfinite(references.test_brier).all()
    assert (tmp_path / "run.json").is_file()
