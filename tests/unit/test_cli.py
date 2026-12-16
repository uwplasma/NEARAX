import json
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

from pyqsc_jax import Qsc, cli


def test_toml_matches_python(tmp_path, monkeypatch, capsys):
    path = tmp_path / "case.toml"
    monkeypatch.setattr(sys, "argv", ["pyqsc-jax", str(path)])
    sample = Path(__file__).parents[2] / "examples" / "qa.toml"
    for order in ("r1", "r2", "r3"):
        text = sample.read_text().replace('"r2"', f'"{order}"')
        path.write_text(text)
        cli.run()
        actual = json.loads(capsys.readouterr().out)
        case = Qsc(**tomllib.loads(text))
        expected = dict(
            iota=float(case.iota),
            axis_length=float(case.axis_length),
            max_elongation=float(case.elongation.max()),
            sigma_residual=float(case.root_report.residual_norm),
        )
        if order != "r1":
            expected.update(
                B20_variation=float(case.B20_variation), r_singularity=float(case.r_singularity)
            )
        assert actual == pytest.approx(expected, rel=1e-12, abs=1e-14)


def test_bad_case(tmp_path, monkeypatch):
    path = tmp_path / "bad.toml"
    monkeypatch.setattr(sys, "argv", ["pyqsc-jax"])
    with pytest.raises(SystemExit, match="Usage"):
        cli.run()
    sys.argv.append(str(path))
    for text in (None, "rc = [", "typo = 1", "[root_options]"):
        if text is not None:
            path.write_text(text)
        with pytest.raises(SystemExit, match="bad.toml"):
            cli.run()


def test_unconverged_case(tmp_path, monkeypatch, capsys):
    path = tmp_path / "case.toml"
    path.write_text("")
    monkeypatch.setattr(sys, "argv", ["pyqsc-jax", str(path)])
    report = SimpleNamespace(converged=False, residual_norm=1.0)
    case = SimpleNamespace(
        root_report=report,
        iota=0,
        axis_length=1,
        elongation=SimpleNamespace(max=lambda: 1),
        second_order=True,
        linear_report=SimpleNamespace(converged=False),
    )
    monkeypatch.setattr(cli, "Qsc", lambda: case)
    for reason in ("Sigma", "Second-order"):
        with pytest.raises(SystemExit, match=reason):
            cli.run()
        report.converged = True
    assert capsys.readouterr().out == ""
