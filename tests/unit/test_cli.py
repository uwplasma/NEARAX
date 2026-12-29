import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from nearax import Qic, Qsc, cli, optimize_B2c, total_field_jet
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
        second_order=SimpleNamespace(beta_1_report=SimpleNamespace(converged=False)),
        linear_report=SimpleNamespace(converged=False),
    )
    monkeypatch.setattr(cli, "Qsc", lambda **kwargs: case)
    for reason in ("Sigma", "Second-order", "beta_1"):
        with pytest.raises(SystemExit, match=reason):
            cli.run()
        if reason == "Sigma":
            report.converged = True
        elif reason == "Second-order":
            case.linear_report.converged = True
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
        'kind = "tokamak"',
        "preset = 42",
        'omn_method = "bogus"',
        "inflection_modes = [2]",
        "d_over_curvature_spline = [0.5]",
        'd_over_curvature = "bad"',
    ):
        path.write_text(assignment)
        with pytest.raises(SystemExit, match=assignment.split()[0] + " must be"):
            cli.run()


def test_help(monkeypatch, capsys):
    for option in ("-h", "--help"):
        monkeypatch.setattr(sys, "argv", ["nearax", option])
        cli.run()
        assert "Usage: nearax case.toml" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["nearax", "--pretty", "--help"])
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


def test_list_presets_and_preset_cli(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["nearax", "--list-presets"])
    cli.run()
    presets = capsys.readouterr().out.strip().splitlines()
    assert "r2 section 5.1" in presets
    assert "precise QA" in presets

    vmec_out = tmp_path / "input.preset"
    json_out = tmp_path / "summary.json"
    npz_out = tmp_path / "arrays.npz"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "nearax",
            "--preset",
            "r2 section 5.3",
            "--nphi",
            "31",
            "--order",
            "r2",
            "--optimize-b2c",
            "--b20",
            "--mercier",
            "--singularity",
            "--residuals",
            "--field-jet",
            "--plasma-radius",
            "0.05",
            "--plasma-angular-resolution",
            "32",
            "--to-vmec",
            str(vmec_out),
            "--r",
            "0.03",
            "--json",
            str(json_out),
            "--npz",
            str(npz_out),
            "--pretty",
        ],
    )
    cli.run()
    stdout_text = capsys.readouterr().out
    assert "\n  " in stdout_text
    summary = json.loads(stdout_text)
    assert json.loads(json_out.read_text()) == summary

    ref = optimize_B2c(Qsc.from_paper("r2 section 5.3", nphi=31, order="r2"))
    assert summary["optimize"]["B2c_optimal"] == pytest.approx(float(ref.B2c_optimal), rel=1e-11)
    assert summary["b20"]["weighted_l2"] == pytest.approx(
        float(ref.diagnostics.weighted_l2), rel=1e-11
    )
    assert summary["mercier"]["DMerc_times_r2"] == pytest.approx(
        float(ref.solution.DMerc_times_r2), rel=1e-11
    )
    assert summary["singularity"]["r_singularity"] == pytest.approx(
        float(ref.solution.r_singularity), rel=1e-11
    )
    assert summary["second_order_max_residual"] < 1e-11
    assert summary["field_jet"]["maximum_divergence"] == pytest.approx(
        float(total_field_jet(ref.solution).maximum_divergence), rel=1e-11
    )
    assert summary["plasma"]["formal_radius"] == pytest.approx(0.05)
    # Default VMEC export upgrades r2 solutions to r3 for flux-surface consistency.
    assert summary["vmec"]["order"] == "r3"
    assert vmec_out.is_file()
    assert "order = r3" in vmec_out.read_text()

    data = np.load(npz_out)
    for key in ("phi", "X20", "field_jet_hessian", "plasma_field", "vmec_RBC"):
        assert key in data


def test_sectioned_qic_toml_r1_r2_r3_and_spline(tmp_path, monkeypatch, capsys):
    for order in ("r1", "r2", "r3"):
        path = tmp_path / f"qi_{order}.toml"
        vmec_path = tmp_path / f"input.qi_{order}"
        npz_path = tmp_path / f"qi_{order}.npz"
        extra_sections = ""
        if order != "r1":
            extra_sections = f"""
[diagnostics]
b20 = true
singularity = true
residuals = true

[field_jet]
enabled = true

[vmec]
path = "{vmec_path}"
r = 0.015
order = "solution"
ntheta = 24
mpol = 6
ntor = 6
ns_array = [15]
ftol_array = [1e-12]
niter_array = [1000]
"""
        path.write_text(
            f"""
[equilibrium]
kind = "qic"
order = "{order}"
nphi = 51
p2 = -150000.0
I2 = 0.0
sigma0 = 0.0

[axis]
rc = [1.0, 0.0, -0.2, 0.0]
zs = [0.0, 0.0, 0.35, 0.0]
nfp = 1

[qi]
B0_vals = [1.1, 0.12]
d_over_curvature_spline = [0.58, 0.60, 0.62, 0.60, 0.58]
omn_method = "simple-fourier"
k_buffer = 3
inflection_modes = [2, 1]

[second_order]
X2c_vals = [0.0, 0.04]
X2s_vals = [0.02, -0.01]

[solver]
atol = 1e-12
rtol = 1e-12
max_steps = 25

[output]
npz = "{npz_path}"
{extra_sections}
"""
        )
        monkeypatch.setattr(sys, "argv", ["nearax", str(path)])
        cli.run()
        actual = json.loads(capsys.readouterr().out)
        ref = Qic(
            rc=(1.0, 0.0, -0.2, 0.0),
            zs=(0.0, 0.0, 0.35, 0.0),
            nfp=1,
            B0_vals=(1.1, 0.12),
            d_over_curvature_spline=(0.58, 0.60, 0.62, 0.60, 0.58),
            omn_method="simple-fourier",
            k_buffer=3,
            p2=-150000.0,
            X2c_vals=(0.0, 0.04),
            X2s_vals=(0.02, -0.01),
            order=order,
            nphi=51,
        )
        assert actual["iota"] == pytest.approx(float(ref.iota), rel=1e-11)
        if order != "r1":
            assert actual["B20_variation"] == pytest.approx(float(ref.B20_variation), rel=1e-11)
            assert actual["vmec"]["order"] == order
            assert vmec_path.is_file()
        if order == "r3":
            assert actual["flux_constraint_residual"] == pytest.approx(
                float(ref.third_order.flux_constraint_residual), rel=1e-11
            )
        data = np.load(npz_path)
        assert "B0" in data and "d_bar" in data


def test_vmec_order_modes_and_mocked_vmex(tmp_path, monkeypatch, capsys):
    # Test explicit vmec.order = r1 / r2 / r3 on an r3 preset and mocked [vmex].
    path = tmp_path / "vmex_case.toml"
    vmec_r2 = tmp_path / "input.r2"
    npz_out = tmp_path / "vmex.npz"
    path.write_text(
        f"""
[equilibrium]
preset = "r2 section 5.1"
nphi = 31
order = "r3"

[vmec]
path = "{vmec_r2}"
r = 0.02
order = "r2"
ntheta = 20
mpol = 5
ntor = 5

[vmex]
enabled = true
r = 0.02
qs_surfaces = [0.5, 1.0]
helicity_m = 1
helicity_n = 0
ntheta = 20
mpol = 5
ntor = 5
ns_array = [7, 15]
ftol_array = [1e-8, 1e-10]
ftol = 1e-10
max_iterations = 2000
adjoint_tol = 1e-10
multigrid = true

[output]
npz = "{npz_out}"
"""
    )

    class _FakeProblem:
        vmex_version = "0.18.3"

        def solve(self):
            return SimpleNamespace(
                quantities=SimpleNamespace(
                    s=np.array([0.0, 0.5, 1.0]),
                    iota=np.array([0.41, 0.415, 0.42]),
                    quasisymmetry=np.array([1e-3, 2e-3]),
                    aspect=10.0,
                    volume=1.5,
                    magnetic_well=0.02,
                    magnetic_energy=0.8,
                    thermal_energy=0.0,
                )
            )

    monkeypatch.setattr(cli, "to_vmex_problem", lambda sol, **kw: _FakeProblem())
    monkeypatch.setattr(sys, "argv", ["nearax", str(path)])
    cli.run()
    summary = json.loads(capsys.readouterr().out)
    assert summary["vmec"]["order"] == "r2"
    assert "order = r2" in vmec_r2.read_text()
    assert summary["vmex"]["iota_axis"] == pytest.approx(0.41)
    assert summary["vmex"]["quasisymmetry"] == pytest.approx([1e-3, 2e-3])
    data = np.load(npz_out)
    assert "vmex_iota" in data

    # Also check --vmec-order r1 on r3 preset and error for r3 on r1 preset
    vmec_r1 = tmp_path / "input.r1"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "nearax",
            "--preset",
            "r2 section 5.1",
            "--nphi",
            "31",
            "--to-vmec",
            str(vmec_r1),
            "--r",
            "0.02",
            "--vmec-order",
            "r1",
        ],
    )
    cli.run()
    assert json.loads(capsys.readouterr().out)["vmec"]["order"] == "r1"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "nearax",
            "--preset",
            "r1 section 5.1",
            "--nphi",
            "31",
            "--to-vmec",
            str(tmp_path / "fail.vmec"),
            "--vmec-order",
            "r3",
        ],
    )
    with pytest.raises(SystemExit, match="requires a second- or third-order"):
        cli.run()


def test_section_validation_and_conflicts(tmp_path, monkeypatch):
    path = tmp_path / "bad_section.toml"
    monkeypatch.setattr(sys, "argv", ["nearax", str(path)])
    bad_cases = [
        ("equilibrium = 1", "must be a TOML table"),
        ("[equilibrium]\nbogus = 1", "Unsupported TOML key 'equilibrium.bogus'"),
        ("nfp = 2\n[axis]\nnfp = 2", "Duplicate TOML key 'nfp'"),
        (
            'kind = "qic"\netabar = 1.0\n[axis]\nrc = [1.0, 0.0, -0.2]\nzs = [0.0, 0.0, 0.2]',
            "Qsc-only",
        ),
        (
            'kind = "qsc"\nB0_vals = [1.0, 0.1]\n[axis]\nrc = [1.0, 0.1]\nzs = [0.0, 0.1]',
            "Qic-only",
        ),
        ("[solver]\natol = -1.0", "atol must be"),
        ("[solver]\nmax_steps = -1", "max_steps must be"),
        ('[solver]\nexact_condition_number = "yes"', "exact_condition_number must be"),
        ('[optimize]\noptimize_B2c = "yes"', "optimize_B2c must be"),
        ("[optimize]\nsmooth_maximum_power = 1", "smooth_maximum_power must be"),
        ("[optimize]\ndegeneracy_tolerance = -1.0", "degeneracy_tolerance must be"),
        ('[diagnostics]\nb20 = "yes"', "b20 must be"),
        ("[diagnostics]\nsmooth_maximum_power = 1", "smooth_maximum_power must be"),
        ("[diagnostics]\nangular_resolution = 4", "angular_resolution must be"),
        ("[diagnostics]\nnewton_iterations = -1", "newton_iterations must be"),
        ('[field_jet]\nenabled = "yes"', "enabled must be"),
        ('[plasma]\nenabled = "yes"', "enabled must be"),
        ("[plasma]\nformal_radius = 0.0", "formal_radius must be"),
        ("[plasma]\nangular_resolution = 4", "angular_resolution must be"),
        (
            '[plasma]\nenabled = true\n[equilibrium]\npreset = "r2 section 5.1"',
            "formal_radius is required",
        ),
        ("[vmec]\npath = ''", "path must be"),
        ('[vmec]\npath = "x"\norder = "r9"', "vmec.order must be"),
        ('[vmec]\npath = "x"\nr = -0.1', "r must be"),
        ('[vmec]\npath = "x"\ntoroidal_angle_tolerance = -1.0', "toroidal_angle_tolerance must be"),
        ('[vmec]\npath = "x"\nmpol = 0', "mpol must be"),
        ('[vmec]\npath = "x"\nntor = -1', "ntor must be"),
        ('[vmec]\npath = "x"\nns_array = []', "ns_array must be"),
        ('[vmec]\npath = "x"\nftol_array = []', "ftol_array must be"),
        ('[vmec]\nr = 0.02\n[equilibrium]\npreset = "r2 section 5.1"', "vmec.path is required"),
        ('[vmex]\nenabled = "yes"', "enabled must be"),
        ("[vmex]\nr = 0.0", "r must be"),
        ("[vmex]\ntoroidal_angle_tolerance = -1.0", "toroidal_angle_tolerance must be"),
        ('[vmex]\nqs_surfaces = ["bad"]', "qs_surfaces must be"),
        ("[vmex]\nhelicity_m = 1.5", "helicity_m must be"),
        ("[vmex]\nmpol = 0", "mpol must be"),
        ("[vmex]\nntor = -1", "ntor must be"),
        ("[vmex]\nns_array = []", "ns_array must be"),
        ("[vmex]\nftol_array = []", "ftol_array must be"),
        ("[output]\njson = ''", "json must be"),
        ('[output]\npretty = "yes"', "pretty must be"),
    ]
    for text, match in bad_cases:
        path.write_text(text)
        with pytest.raises(SystemExit, match=match):
            cli.run()

    # Invalid CLI flag values
    for argv in (
        ["nearax", "--pretty"],
        ["nearax", "--order", "bad"],
        ["nearax", "--preset", "r2 section 5.1", "--r", "-0.1"],
        ["nearax", "--preset", "r2 section 5.1", "--plasma-radius", "0.0"],
        ["nearax", "--preset", "r2 section 5.1", "--plasma-angular-resolution", "4"],
    ):
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit):
            cli.run()


def test_cli_additional_branches(tmp_path, monkeypatch, capsys):
    # Cover --order 2, --diagnostics, --vmex --r, [optimize], [diagnostics].smooth_maximum_power,
    # and vmec order upgrade/error paths.
    path = tmp_path / "opt_diag.toml"
    vmec_r3 = tmp_path / "input.r3"
    path.write_text(
        f"""
[equilibrium]
preset = "r2 section 5.1"
nphi = 31
order = "r2"

[optimize]
optimize_B2c = true
smooth_maximum_power = 8
degeneracy_tolerance = 1e-24

[diagnostics]
b20 = true
smooth_maximum_power = 8
singularity = true
angular_resolution = 64
newton_iterations = 6

[vmec]
path = "{vmec_r3}"
r = 0.02
order = "r3"
ntheta = 20
mpol = 5
ntor = 5
"""
    )
    monkeypatch.setattr(sys, "argv", ["nearax", str(path), "--order", "2", "--diagnostics"])
    cli.run()
    summary = json.loads(capsys.readouterr().out)
    assert summary["vmec"]["order"] == "r3"
    assert summary["optimize"]["B2c_optimal"] != 0.0

    # --vmex --r with mocked to_vmex_problem
    class _FakeProblem:
        vmex_version = "0.18.3"

        def solve(self):
            return SimpleNamespace(
                quantities=SimpleNamespace(
                    s=np.array([0.0, 1.0]),
                    iota=np.array([0.4, 0.4]),
                    quasisymmetry=np.array([]),
                    aspect=10.0,
                    volume=1.0,
                    magnetic_well=0.01,
                    magnetic_energy=1.0,
                    thermal_energy=0.0,
                )
            )

    monkeypatch.setattr(cli, "to_vmex_problem", lambda sol, **kw: _FakeProblem())
    monkeypatch.setattr(
        sys,
        "argv",
        ["nearax", "--preset", "r1 section 5.1", "--nphi", "31", "--vmex", "--r", "0.02"],
    )
    cli.run()
    assert "quasisymmetry" not in json.loads(capsys.readouterr().out)["vmex"]

    # vmec.order = r2 on r1 raises cleanly
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "nearax",
            "--preset",
            "r1 section 5.1",
            "--nphi",
            "31",
            "--to-vmec",
            str(tmp_path / "bad_r2.vmec"),
            "--vmec-order",
            "r2",
        ],
    )
    with pytest.raises(SystemExit, match="requires a second-order"):
        cli.run()
