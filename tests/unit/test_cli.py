import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from nearax import Qsc, cli
from nearax.cli import tomllib


def test_toml_matches_python(tmp_path, monkeypatch, capsys):
    path = tmp_path / "case.toml"
    monkeypatch.setattr(sys, "argv", ["nearax", str(path)])
    sample = Path(__file__).parents[1] / "data" / "qa.toml"
    readme = (sample.parents[2] / "README.md").read_text()
    assert tomllib.loads(readme.split("```toml")[1].split("```")[0]) == tomllib.loads(
        sample.read_text()
    )
    for order in ("r1", "r2", "r3"):
        text = sample.read_text().replace('"r2"', f'"{order}"')
        text += "\ndiagnostics = false\n"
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
        if order == "r3":
            expected["flux_constraint_residual"] = float(case.third_order.flux_constraint_residual)
        assert actual == pytest.approx(expected, rel=1e-12, abs=1e-14)


def test_bad_case(tmp_path, monkeypatch):
    path = tmp_path / "bad.toml"
    monkeypatch.setattr(sys, "argv", ["nearax"])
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
    path.write_text("rc = [1]\nzs = [0]")
    monkeypatch.setattr(sys, "argv", ["nearax", str(path)])
    report = SimpleNamespace(converged=False, residual_norm=1.0)
    case = SimpleNamespace(
        root_report=report,
        iota=0,
        axis_length=1,
        elongation=SimpleNamespace(max=lambda: 1),
        second_order=True,
        linear_report=SimpleNamespace(converged=False),
    )
    monkeypatch.setattr(cli, "Qsc", lambda **kwargs: case)
    for reason in ("Sigma", "Second-order"):
        with pytest.raises(SystemExit, match=reason):
            cli.run()
        report.converged = True
    assert capsys.readouterr().out == ""


def test_wrong_types(tmp_path, monkeypatch):
    path = tmp_path / "bad.toml"
    monkeypatch.setattr(sys, "argv", ["nearax", str(path)])
    for assignment in (
        'diagnostics = "false"',
        "order = true",
        "order = 2.0",
        'order = "3"',
        "sG = 1.0",
        "spsi = true",
        "nphi = 31.0",
        'etabar = "0.5"',
        "etabar = true",
        "B0 = nan",
        "rc = [1.0, true]",
        'rc = "abc"',
        "zs = [inf]",
    ):
        path.write_text(assignment)
        with pytest.raises(SystemExit, match=assignment.split()[0] + " must be"):
            cli.run()


def test_help(monkeypatch, capsys):
    for option in ("-h", "--help"):
        monkeypatch.setattr(sys, "argv", ["nearax", option])
        cli.run()
        assert "Usage: nearax case.toml" in capsys.readouterr().out


def test_old_command_gives_one_notice(monkeypatch, capsys):
    project = tomllib.loads((Path(__file__).parents[2] / "pyproject.toml").read_text())["project"]
    assert project["scripts"]["pyqsc-jax"] == "nearax.cli:run_deprecated"
    monkeypatch.setattr(sys, "argv", ["pyqsc-jax", "--help"])
    cli.run_deprecated()
    output = capsys.readouterr()
    assert output.err == "pyqsc-jax is now nearax: run nearax instead.\n"
    assert output.out.startswith("Usage: nearax case.toml")


def test_cold_finite_beta(tmp_path):
    path = tmp_path / "finite.toml"
    path.write_text("""rc = [1, 0.09]
zs = [0, -0.09]
nfp = 2
nphi = 31
etabar = 0.95
B2c = -0.7
I2 = 0.9
p2 = -600000
order = 2
diagnostics = false
""")
    case = Qsc(**tomllib.loads(path.read_text()))
    result = subprocess.run(
        [sys.executable, "-c", "from nearax.cli import run; run()", str(path)],
        env=dict(os.environ, JAX_ENABLE_X64="false", PYTHONPATH=str(Path(cli.__file__).parents[1])),
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    actual = json.loads(result.stdout)
    assert actual["iota"] == pytest.approx(float(case.iota), abs=1e-12)
    assert actual["B20_variation"] == pytest.approx(float(case.B20_variation), abs=1e-12)
