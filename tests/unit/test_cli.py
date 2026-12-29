import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import nearax as nax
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
    for argv in (["nearax", "-h"], ["nearax", "--help"], ["nearax", "--pretty", "--help"]):
        monkeypatch.setattr(sys, "argv", argv)
        cli.run()
        out = capsys.readouterr().out
        assert out.startswith("Usage: nearax case.toml")
        assert "--preset" in out
        assert "--set" in out
        assert "--to-vmec" in out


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
    path.write_text(
        "rc = [1, 0.09]\nzs = [0, -0.09]\nnfp = 2\nnphi = 31\n"
        "etabar = 0.95\nB2c = -0.7\nI2 = 0.9\np2 = -600000\norder = 2\ndiagnostics = false\n"
    )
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


def test_list_presets_and_set_cli(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["nearax", "--list-presets"])
    cli.run()
    presets = capsys.readouterr().out.strip().splitlines()
    assert "r2 section 5.1" in presets
    assert "precise QA" in presets

    vmec_out = tmp_path / "input.preset"
    json_out = tmp_path / "summary.json"
    npz_stem = tmp_path / "arrays"  # no .npz suffix: must write arrays.npz and report it
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "nearax",
            "--preset",
            "r2 section 5.3",
            "--order",
            "r2",
            "--set",
            "equilibrium.nphi=31",
            "--set",
            "optimize.enabled=true",
            "--set",
            "diagnostics.b20=true",
            "--set",
            "diagnostics.mercier=true",
            "--set",
            "diagnostics.singularity=true",
            "--set",
            "diagnostics.residuals=true",
            "--set",
            "field_jet.enabled=true",
            "--set",
            "plasma.formal_radius=0.05",
            "--set",
            "plasma.angular_resolution=32",
            "--to-vmec",
            str(vmec_out),
            "--r",
            "0.03",
            "--json",
            str(json_out),
            "--npz",
            str(npz_stem),
            "--pretty",
        ],
    )
    cli.run()
    stdout_text = capsys.readouterr().out
    assert "\n  " in stdout_text
    summary = json.loads(stdout_text)
    assert json.loads(json_out.read_text()) == summary
    expected_npz = tmp_path / "arrays.npz"
    assert expected_npz.is_file()
    assert summary["output"] == {"json": str(json_out), "npz": str(expected_npz)}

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
    assert summary["vmec"]["order"] == "r3"
    assert vmec_out.is_file()
    assert "order = r3" in vmec_out.read_text()

    data = np.load(expected_npz)
    for key in (
        "phi",
        "sigma",
        "X20",
        "beta_0",
        "field_jet_hessian",
        "plasma_field",
        "vmec_RBC",
        "vmec_RBS",
        "vmec_ZBC",
        "vmec_ZBS",
        "r_singularity_vs_varphi",
    ):
        assert key in data


def test_set_negative_scientific_and_asymmetric_npz(tmp_path, monkeypatch, capsys):
    vmec_out = tmp_path / "input.asym"
    npz_out = tmp_path / "asym.npz"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "nearax",
            "--preset",
            "r2 section 5.1",
            "--set",
            "equilibrium.nphi=31",
            "--set",
            "equilibrium.sigma0=0.1",
            "--set",
            "equilibrium.p2=-6e5",
            "--set",
            "second_order.B2c=-0.5",
            "--to-vmec",
            str(vmec_out),
            "--r",
            "0.02",
            "--npz",
            str(npz_out),
        ],
    )
    cli.run()
    summary = json.loads(capsys.readouterr().out)
    assert summary["vmec"]["lasym"] is True
    ref = Qsc.from_paper("r2 section 5.1", nphi=31, sigma0=0.1, p2=-6e5, B2c=-0.5)
    assert summary["iota"] == pytest.approx(float(ref.iota), rel=1e-11)
    assert summary["B20_variation"] == pytest.approx(float(ref.B20_variation), rel=1e-11)
    data = np.load(npz_out)
    for key in ("vmec_RBC", "vmec_RBS", "vmec_ZBC", "vmec_ZBS"):
        assert key in data
        assert np.max(np.abs(data[key])) > 0.0


def test_present_sections_run_by_default_and_disable(tmp_path, monkeypatch, capsys):
    path = tmp_path / "present.toml"
    path.write_text(
        """
[equilibrium]
preset = "r2 section 5.3"
nphi = 31
order = "r2"

[optimize]

[field_jet]
enabled = false
"""
    )
    monkeypatch.setattr(sys, "argv", ["nearax", str(path)])
    cli.run()
    summary = json.loads(capsys.readouterr().out)
    assert "optimize" in summary
    assert "field_jet" not in summary


def test_qic_structured_toml_orders(tmp_path, monkeypatch, capsys):
    for order in ("r1", "r2", "r3"):
        path = tmp_path / f"qi_{order}.toml"
        vmec_path = tmp_path / f"input.qi_{order}"
        npz_path = tmp_path / f"qi_{order}.npz"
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

[output]
npz = "{npz_path}"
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
        if order == "r3":
            assert actual["flux_constraint_residual"] == pytest.approx(
                float(ref.third_order.flux_constraint_residual), rel=1e-11
            )
        assert actual["vmec"]["order"] == order
        assert vmec_path.is_file()
        data = np.load(npz_path)
        assert "B0" in data and "d_bar" in data


def test_shared_export_order_and_vmex_mock(tmp_path, monkeypatch, capsys):
    # Both [vmec] and [vmex] share one upgraded r3 export and shared r when order is r2 and auto.
    path = tmp_path / "shared.toml"
    vmec_out = tmp_path / "input.shared"
    path.write_text(
        f"""
[equilibrium]
preset = "r2 section 5.1"
nphi = 31
order = "r2"

[vmec]
path = "{vmec_out}"
r = 0.02
ntheta = 20
mpol = 5
ntor = 5

[vmex]
ns_array = [7, 13]
"""
    )
    seen_orders = []
    seen_radii = []

    class _FakeProblem:
        vmex_version = "0.18.3"
        ftol = 1e-10
        input = SimpleNamespace(ftol_array=np.array([1e-10]))

        def solve(self):
            return SimpleNamespace(
                solution=SimpleNamespace(state="fake_state", runtime="fake_runtime"),
                quantities=SimpleNamespace(
                    s=np.array([0.0, 0.5, 1.0]),
                    iota=np.array([0.41, 0.415, 0.42]),
                    quasisymmetry=np.array([1e-3, 2e-3]),
                    aspect=10.0,
                    volume=1.5,
                    magnetic_well=0.02,
                    magnetic_energy=0.8,
                    thermal_energy=0.0,
                ),
            )

    def _fake_vmex(sol, **kw):
        seen_orders.append("r3" if sol.third_order is not None else "r2")
        seen_radii.append(kw.get("r"))
        return _FakeProblem()

    fake_forces = SimpleNamespace(fsqr=1e-13, fsqz=2e-14, fsql=3e-15)
    fake_vmex_mod = SimpleNamespace(
        implicit=SimpleNamespace(evaluate_forces=lambda st, rt: (None, fake_forces, None))
    )
    monkeypatch.setitem(sys.modules, "vmex", fake_vmex_mod)
    monkeypatch.setattr(nax, "to_vmex_problem", _fake_vmex)
    monkeypatch.setattr(sys, "argv", ["nearax", str(path)])
    cli.run()
    summary = json.loads(capsys.readouterr().out)
    assert seen_orders == ["r3"]
    assert seen_radii == [pytest.approx(0.02)]
    assert summary["vmec"]["order"] == "r3"
    assert summary["vmex"]["order"] == "r3"
    assert summary["vmex"]["converged"] is True
    assert summary["vmex"]["fsqr"] == pytest.approx(1e-13)

    # Strict convergence failures: missing state/runtime, trailing NaN, negative, and > ftol.
    prob = _FakeProblem()
    for bad_eq in (
        SimpleNamespace(solution=None),
        SimpleNamespace(solution=SimpleNamespace(state="s", runtime=None)),
        SimpleNamespace(solution=SimpleNamespace(state=None, runtime="r")),
    ):
        with pytest.raises(RuntimeError, match="state and runtime"):
            cli._vmex_forces(prob, bad_eq)

    ok_eq = SimpleNamespace(solution=SimpleNamespace(state="s", runtime="r"))
    for bad_forces in (
        SimpleNamespace(fsqr=1e-13, fsqz=float("nan"), fsql=0.0),
        SimpleNamespace(fsqr=-1e-12, fsqz=0.0, fsql=0.0),
        SimpleNamespace(fsqr=1e-3, fsqz=1e-4, fsql=1e-5),
    ):
        monkeypatch.setitem(
            sys.modules,
            "vmex",
            SimpleNamespace(
                implicit=SimpleNamespace(
                    evaluate_forces=lambda st, rt, f=bad_forces: (None, f, None)
                )
            ),
        )
        with pytest.raises(RuntimeError, match="VMEX solve did not converge"):
            cli._vmex_forces(prob, ok_eq)

    # Explicit r1 downgrade and invalid r3 on r1
    vmec_r1 = tmp_path / "input.r1"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "nearax",
            "--preset",
            "r2 section 5.1",
            "--set",
            "equilibrium.nphi=31",
            "--to-vmec",
            str(vmec_r1),
            "--r",
            "0.02",
            "--set",
            "vmec.order=r1",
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
            "--set",
            "equilibrium.nphi=31",
            "--to-vmec",
            str(tmp_path / "fail.vmec"),
            "--set",
            "vmec.order=r3",
        ],
    )
    with pytest.raises(SystemExit, match="requires a second-order"):
        cli.run()


def test_live_vmex_cli(tmp_path, monkeypatch, capsys):
    pytest.importorskip("vmex")
    path = tmp_path / "live_vmex.toml"
    vmec_out = tmp_path / "input.live"
    npz_out = tmp_path / "live.npz"
    path.write_text(
        f"""
[equilibrium]
preset = "r2 section 5.1"
nphi = 31
order = "r2"

[vmec]
path = "{vmec_out}"
r = 0.02
ntheta = 16
mpol = 4
ntor = 4

[vmex]
r = 0.02
ntheta = 16
mpol = 4
ntor = 4
ns_array = [7, 13]
ftol = 1e-10
qs_surfaces = [0.5, 1.0]

[output]
npz = "{npz_out}"
"""
    )
    monkeypatch.setattr(sys, "argv", ["nearax", str(path)])
    cli.run()
    summary = json.loads(capsys.readouterr().out)
    assert summary["vmec"]["order"] == "r3"
    assert summary["vmex"]["order"] == "r3"
    assert summary["vmex"]["converged"] is True
    assert summary["vmex"]["fsqr"] <= 1e-10
    assert summary["vmex"]["fsqz"] <= 1e-10
    assert summary["vmex"]["fsql"] <= 1e-10
    assert summary["vmex"]["iota_axis"] == pytest.approx(summary["iota"], abs=1e-2)
    data = np.load(npz_out)
    assert "vmex_s" in data and "vmex_iota" in data


def test_path_collisions_refused_before_solving(tmp_path, monkeypatch):
    case = tmp_path / "case.toml"
    original = 'preset = "r1 section 5.1"\nnphi = 15\n'
    case.write_text(original)
    solved = []
    monkeypatch.setattr(cli, "_solve_eq", lambda cfg: solved.append(cfg))

    # Relative path collision with input TOML
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["nearax", "case.toml", "--json", "./case.toml"])
    with pytest.raises(SystemExit, match="path collision"):
        cli.run()
    assert case.read_text() == original
    assert solved == []

    # Symlink pointing to input TOML
    link = tmp_path / "alias.toml"
    link.symlink_to(case)
    monkeypatch.setattr(sys, "argv", ["nearax", str(case), "--to-vmec", str(link)])
    with pytest.raises(SystemExit, match="path collision"):
        cli.run()
    assert case.read_text() == original
    assert solved == []

    # Colliding output.json and normalized output.npz (with implicit .npz suffix)
    monkeypatch.setattr(sys, "argv", ["nearax", str(case), "--json", "out.npz", "--npz", "out"])
    with pytest.raises(SystemExit, match="path collision"):
        cli.run()
    assert solved == []

    # Hardlink alias to input TOML
    hardlink = tmp_path / "hardlink.json"
    os.link(case, hardlink)
    monkeypatch.setattr(sys, "argv", ["nearax", str(case), "--json", str(hardlink)])
    with pytest.raises(SystemExit, match="path collision"):
        cli.run()
    assert case.read_text() == original
    assert solved == []

    # Case-insensitive filesystem alias (e.g. macOS APFS)
    upper = tmp_path / "CASE.TOML"
    if upper.exists() and os.path.samefile(case, upper):
        monkeypatch.setattr(sys, "argv", ["nearax", str(case), "--json", str(upper)])
        with pytest.raises(SystemExit, match="path collision"):
            cli.run()
        assert case.read_text() == original
        assert solved == []

    # Case-equivalent absent output destinations (e.g. macOS APFS)
    monkeypatch.setattr(
        sys, "argv", ["nearax", str(case), "--json", "Report.npz", "--npz", "report"]
    )
    with pytest.raises(SystemExit, match="path collision"):
        cli.run()
    assert not (tmp_path / "Report.npz").exists()
    assert not (tmp_path / "report.npz").exists()
    assert solved == []


def test_section_validation_and_conflicts(tmp_path, monkeypatch):
    path = tmp_path / "bad_section.toml"
    monkeypatch.setattr(sys, "argv", ["nearax", str(path)])
    bad_cases = [
        ("equilibrium = 1", "must be a TOML table"),
        ("[equilibrium]\nbogus = 1", "Unsupported TOML key 'equilibrium.bogus'"),
        ("nfp = 2\n[axis]\nnfp = 2", "Duplicate TOML key 'nfp'"),
        ("nfp = 2", "rc and zs are required"),
        (
            'kind = "qic"\netabar = 1.0\n[axis]\nrc = [1.0, 0.0, -0.2]\nzs = [0.0, 0.0, 0.2]',
            "Qsc-only",
        ),
        (
            'kind = "qsc"\nB0_vals = [1.0, 0.1]\n[axis]\nrc = [1.0, 0.1]\nzs = [0.0, 0.1]',
            "Qic-only",
        ),
        ("[solver]\natol = -1.0", "atol must be"),
        ("[vmec]\nr = 0.02", "vmec.path is required"),
        ('[vmec]\npath = "a.vmec"\norder = "bad"', "order must be"),
        ('[vmec]\npath = "a.vmec"\nnewton_iterations = 0', "newton_iterations must be"),
        (
            '[vmec]\npath = "a.vmec"\norder = "r2"\n[vmex]\norder = "r3"',
            "vmec.order and vmex.order must match",
        ),
        ('[vmec]\npath = "a.vmec"\nr = 0.02\n[vmex]\nr = 0.05', "vmec.r and vmex.r must match"),
        ('[vmec]\npath = "a.vmec"\n[vmex]', "r must be set when both"),
        (
            "[diagnostics]\nsmooth_maximum_power = 8",
            "diagnostics.smooth_maximum_power requires diagnostics.b20 = true",
        ),
        (
            "[diagnostics]\nangular_resolution = 32",
            "diagnostics.angular_resolution requires diagnostics.singularity = true",
        ),
        (
            "[diagnostics]\nnewton_iterations = 5",
            "diagnostics.newton_iterations requires diagnostics.singularity = true",
        ),
        ("[plasma]\nangular_resolution = 16", "plasma.formal_radius is required"),
        ("[diagnostics]\nsmooth_maximum_power = 1", "smooth_maximum_power must be"),
        ("[diagnostics]\nangular_resolution = 4", "angular_resolution must be"),
        ('[output]\njson = ""', "json must be"),
    ]
    for text, pattern in bad_cases:
        path.write_text(text)
        with pytest.raises(SystemExit, match=pattern):
            cli.run()

    # --r without active export raises clearly
    monkeypatch.setattr(sys, "argv", ["nearax", "--preset", "r1 section 5.1", "--r", "0.02"])
    with pytest.raises(SystemExit, match="--r requires"):
        cli.run()

    # Invalid --set syntax and keys
    for bad_set, pat in (
        ("no_equals", "--set expects"),
        ("bogus.key=1", "Unsupported key"),
        ("unknown=1", "Unsupported key"),
    ):
        monkeypatch.setattr(sys, "argv", ["nearax", "--set", bad_set])
        with pytest.raises(SystemExit, match=pat):
            cli.run()
