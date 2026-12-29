"""Optional equilibrium-code integration: frozen VMEC output, live VMEC, and live VMEX.

Live runs are skipped unless ``NEARAX_VMEC_EXECUTABLE`` or ``NEARAX_RUN_VMEX=1`` is set.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from dataclasses import replace
from pathlib import Path

import jax
import numpy as np
import pytest
from scipy.io import netcdf_file

import nearax as nax
from fixtures import solve_configuration

RUN_VMEX = os.environ.get("NEARAX_RUN_VMEX") == "1"
REFERENCE_DIRECTORY = Path(__file__).resolve().parents[1] / "reference" / "vmec"


def _read_vmec_result(path: Path) -> dict[str, float | int]:
    with netcdf_file(path, "r", mmap=False) as dataset:
        return {
            "ier_flag": int(dataset.variables["ier_flag"].data),
            "iota_axis": float(-dataset.variables["iotaf"].data[0]),
            "fsqr": float(dataset.variables["fsqr"].data),
            "fsqz": float(dataset.variables["fsqz"].data),
            "fsql": float(dataset.variables["fsql"].data),
            "pressure_axis": float(dataset.variables["presf"].data[0]),
        }


def test_frozen_vmec_wout_recovers_near_axis_iota():
    """Regenerate the scalars with VMEC 9.0 on input.qa_r0025 using _read_vmec_result."""

    vmec_input = REFERENCE_DIRECTORY / "input.qa_r0025"
    assert (
        hashlib.sha256(vmec_input.read_bytes()).hexdigest()
        == "5444b159de7562681363f65426e814fb46c11437cf3d1b31e5c20ba7c1fbedc1"
    )
    expected = {
        "ier_flag": 0,
        "iota_axis": 0.418543069691998,
        "fsqr": 7.589358862704765e-11,
        "fsqz": 4.213307210656955e-11,
        "fsql": 2.402075927993851e-11,
        "pressure_axis": 0.0,
    }
    raw = os.getenv("NEARAX_VMEC_REFERENCE")
    if raw:
        wout = Path(raw)
        assert (
            hashlib.sha256(wout.read_bytes()).hexdigest()
            == "0bbbb1e7681462aec1c6b726edc8d20dc1c18ce00116174159ae330d7ee73835"
        )
        assert _read_vmec_result(wout) == expected
    solution = nax.Qsc(rc=[1.0, 0.045], zs=[0.0, -0.045], nfp=3, etabar=-0.9, nphi=121, order="r2")
    relative_iota_error = abs(expected["iota_axis"] - float(solution.iota)) / abs(
        float(solution.iota)
    )

    assert relative_iota_error < 1.0e-3


@pytest.mark.integration
@pytest.mark.slow
def test_local_vmec_rerun_when_executable_is_requested(tmp_path):
    """A fresh VMEC run of the exported r = 0.0025 QA boundary converges to the near-axis iota."""

    executable = os.environ.get("NEARAX_VMEC_EXECUTABLE")
    if not executable:
        pytest.skip("Set NEARAX_VMEC_EXECUTABLE to rerun the fixed-boundary VMEC case.")
    solution = nax.Qsc(rc=[1.0, 0.045], zs=[0.0, -0.045], nfp=3, etabar=-0.9, nphi=121, order="r2")
    nax.to_vmec(
        solution,
        tmp_path / "input.qa_r0025",
        r=0.0025,
        ntheta=32,
        mpol=6,
        ntor=6,
        parameters={"ns_array": (31,), "ftol_array": (1.0e-10,), "niter_array": (3000,)},
    )
    subprocess.run([executable, "input.qa_r0025"], cwd=tmp_path, check=True, timeout=120)
    result = _read_vmec_result(tmp_path / "wout_qa_r0025.nc")

    assert result["ier_flag"] == 0
    assert max(result["fsqr"], result["fsqz"], result["fsql"]) < 1.0e-9
    np.testing.assert_allclose(result["iota_axis"], solution.iota, rtol=1.0e-3)


@pytest.mark.integration
@pytest.mark.slow
def test_local_vmec_finite_pressure_zero_current_database_case(tmp_path):
    """A finite-pressure, zero-current database case exported to VMEC keeps pressure and iota."""

    executable = os.environ.get("NEARAX_VMEC_EXECUTABLE")
    if not executable:
        pytest.skip("Set NEARAX_VMEC_EXECUTABLE to rerun the finite-beta VMEC case.")
    solution = solve_configuration("database_qa_139524", nphi=241, order="r3")
    export = nax.to_vmec(
        solution,
        tmp_path / "input.qa139524_beta_r0015",
        r=0.0015,
        ntheta=40,
        mpol=8,
        ntor=8,
        parameters={
            "ns_array": (31, 61),
            "ftol_array": (1.0e-9, 1.0e-11),
            "niter_array": (3000, 5000),
        },
    )
    subprocess.run([executable, "input.qa139524_beta_r0015"], cwd=tmp_path, check=True, timeout=120)
    result = _read_vmec_result(tmp_path / "wout_qa139524_beta_r0015.nc")
    torsion_rms = np.sqrt(
        np.sum(np.asarray(solution.torsion**2 * solution.geometry.d_l_d_phi))
        / np.sum(np.asarray(solution.geometry.d_l_d_phi))
    )

    assert solution.inputs.I2 == 0
    assert solution.inputs.p2 != 0
    assert export.curtor == 0
    assert export.pressure_axis > 0
    assert result["pressure_axis"] == pytest.approx(export.pressure_axis)
    assert torsion_rms > 1.0
    assert result["ier_flag"] == 0
    assert max(result["fsqr"], result["fsqz"], result["fsql"]) < 1.0e-9
    np.testing.assert_allclose(result["iota_axis"], solution.iota, rtol=5.0e-4)


def test_vmec_namelist_round_trips_through_vmex_parser(tmp_path):
    """VMEX parses the exported namelist with MPOL = mpol + 1 and identical RBC/ZBS."""

    vmex = pytest.importorskip("vmex")
    solution = solve_configuration("r1_qa", nphi=31)
    export = nax.to_vmec(solution, tmp_path / "input.mpol", r=0.03, ntheta=16, mpol=4, ntor=4)
    parsed = vmex.VmecInput.from_file(export.path)

    assert parsed.mpol == 5
    np.testing.assert_allclose(np.asarray(parsed.rbc), np.asarray(export.boundary.RBC), rtol=1e-15)
    np.testing.assert_allclose(np.asarray(parsed.zbs), np.asarray(export.boundary.ZBS), rtol=1e-15)


def _vmex_problem(solution):
    # The boundary truncation, not the radial grid, sets the error against the near-axis
    # transform: at mpol=3, ntor=2 iota is off by 1.5 %; mpol=5, ntor=4 brings it to 7e-4.
    return nax.to_vmex_problem(
        solution,
        r=0.02,
        ntheta=16,
        mpol=5,
        ntor=4,
        ns_array=(7,),
        # The finite-beta case needs a tighter equilibrium for the implicit pullback.
        ftol=1.0e-12,
        max_iterations=5000,
        adjoint_tol=1.0e-8,
        multigrid=False,
        qs_surfaces=(0.5, 1.0),
    )


def _magnetic_well_gradient(problem):
    return jax.value_and_grad(
        lambda parameters: nax.vmex_radial_quantities(problem, parameters).magnetic_well
    )(problem.parameters)


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.skipif(not RUN_VMEX, reason="Set NEARAX_RUN_VMEX=1 for live VMEX tests.")
def test_vmex_vacuum_profiles_and_implicit_gradient():
    """Live VMEX: axis iota within 0.8 % of near-axis, zero thermal energy, nonzero adjoint."""

    solution = solve_configuration("qa", nphi=31)
    problem = _vmex_problem(solution)
    quantities = problem.solve().quantities

    assert quantities.iota.shape == quantities.s.shape == (7,)
    assert np.all(np.isfinite(np.asarray(quantities.quasisymmetry)))
    np.testing.assert_allclose(quantities.iota[0], solution.iota, rtol=8.0e-3)
    assert float(quantities.thermal_energy) == pytest.approx(0.0, abs=1.0e-14)
    value, gradient = _magnetic_well_gradient(problem)
    assert np.isfinite(float(value))
    assert float(np.linalg.norm(np.asarray(gradient.rbc))) > 0


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.skipif(not RUN_VMEX, reason="Set NEARAX_RUN_VMEX=1 for live VMEX tests.")
def test_vmex_quasihelical_residual_selects_the_default_helicity():
    """Live VMEX, four-period QH: the residual is small for the default helicity only."""

    solution = nax.Qsc(rc=[1.0, 0.265], zs=[0.0, -0.21], nfp=4, etabar=-2.25, nphi=41)
    controls = dict(r=0.03, ntheta=16, mpol=4, ntor=8, ns_array=(11,), ftol=1e-11)
    problem = nax.to_vmex_problem(solution, **controls, max_iterations=5000, qs_surfaces=(0.5,))
    default = problem.quantities()
    opposite = replace(problem, helicity_n=-problem.helicity_n).quantities()
    np.testing.assert_allclose(default.iota[0], solution.iota, rtol=0.05)
    assert float(default.quasisymmetry[0]) < 0.01  # 0.0041; 0.085 with the opposite sign
    assert float(opposite.quasisymmetry[0]) > 0.05


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.skipif(not RUN_VMEX, reason="Set NEARAX_RUN_VMEX=1 for live VMEX tests.")
def test_vmex_quasi_isodynamic_axis_values_converge_as_r_squared(tmp_path):
    """Live VMEX, QI: halving r divides the axis errors of iota and |B| by about four."""

    vmex = pytest.importorskip("vmex")
    solution = nax.Qic(
        rc=[1.0, 0.0, 0.05],
        zs=[0.0, 0.0, -0.2],
        nfp=2,
        B0_vals=[1.0, 0.1],
        d_over_curvature=0.5,
        omn_method="buffer",
        delta=0.3,
        nphi=201,
    )
    controls = {"ns_array": (16,), "ftol_array": (1e-16,), "niter_array": (30000,)}
    # B0 is almost entirely in these harmonics; at higher n the error has a visible r^4 part.
    n = np.arange(6)
    B0 = np.cos(2 * np.outer(n, solution.phi)) @ solution.B0 * np.where(n == 0, 1, 2) / 201
    errors = []
    for name, r in (("large", 0.04), ("small", 0.02)):
        path = tmp_path / f"input.{name}"
        nax.to_vmec(
            solution, path, r=r, ntheta=32, mpol=6, ntor=24, ntor_max=24, parameters=controls
        )
        deck = vmex.VmecInput.from_file(path)
        result = vmex.solve_multigrid(deck, raise_on_max_iterations=True)
        assert result.converged
        wout = vmex.wout_from_result(deck, result)
        # Extrapolate from the first two half-grid surfaces to the axis.
        axis = (np.asarray(wout.xm_nyq) == 0) & (np.asarray(wout.xn_nyq) <= 2 * n[-1])
        B = 1.5 * np.asarray(wout.bmnc)[1, axis] - 0.5 * np.asarray(wout.bmnc)[2, axis]
        iota = -solution.sG * solution.spsi * np.asarray(wout.iotaf)[0]
        errors.append((iota - solution.iota, B - B0))

    for large, small, limit in zip(*errors, (5e-3 * abs(solution.iota), 4e-3), strict=True):
        size = np.linalg.norm(small)
        assert size < limit
        # Zero for errors proportional to r^2, 2 for errors proportional to r, 3 for an offset.
        assert np.linalg.norm(4 * small - large) < 0.5 * size


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.skipif(not RUN_VMEX, reason="Set NEARAX_RUN_VMEX=1 for live VMEX tests.")
def test_vmex_finite_beta_profiles():
    """Live VMEX, finite beta: positive thermal energy and nonzero pressure-scale adjoint."""

    problem = _vmex_problem(solve_configuration("plasma_stellarator", nphi=31))
    assert problem.finite_beta
    assert float(problem.quantities().thermal_energy) > 0
    value, gradient = _magnetic_well_gradient(problem)
    assert np.isfinite(float(value))
    assert float(abs(gradient.pres_scale)) > 0
    assert float(np.linalg.norm(np.asarray(gradient.rbc))) > 0

    # Re-solve on both sides of the pressure scale using the public bridge.
    p = problem.parameters
    h = 1e-3
    plus = problem.quantities(replace(p, pres_scale=p.pres_scale + h))
    minus = problem.quantities(replace(p, pres_scale=p.pres_scale - h))
    fd = (plus.magnetic_well - minus.magnetic_well) / (2 * h)
    np.testing.assert_allclose(gradient.pres_scale, fd, rtol=1e-5)


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.skipif(not RUN_VMEX, reason="Set NEARAX_RUN_VMEX=1 for live VMEX tests.")
def test_qh_magnetic_well_gradient_from_near_axis_inputs():
    """Rebuild both the QH boundary and pressure before every equilibrium solve."""
    import jax.numpy as jnp

    def solution(z):
        return solve_configuration("qh", nphi=31, etabar=z[0], p2=-6e5 * z[2], sG=-1, spsi=-1)

    # Reverse both near-axis signs. The VMEX bridge exports positive PHIEDGE.
    x = jnp.array([1.569, 0.04, 1.0])
    problem = nax.to_vmex_problem(
        solution(x),
        r=float(x[1]),
        ntheta=16,
        mpol=4,
        ntor=3,
        ns_array=(7,),
        ftol=1e-14,
        max_iterations=14000,
        adjoint_tol=1e-11,
        multigrid=False,
        qs_surfaces=(),
    )

    def well(z):
        params = problem.parameters_for(solution(z), radius=z[1])
        return problem.quantities(params).magnetic_well

    value, grad = jax.value_and_grad(well)(x)
    assert np.isfinite(value) and np.all(np.isfinite(grad)) and np.all(np.abs(grad) > 0)
    # At a relative step of 1e-3 the etabar difference has a 0.2% truncation error.
    for h in (1e-4, 3e-5):
        fd = [(well(x + d) - well(x - d)) / (2 * d[i]) for i, d in enumerate(jnp.diag(h * x))]
        np.testing.assert_allclose(grad, fd, rtol=5e-5, atol=0, equal_nan=False)


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.skipif(not RUN_VMEX, reason="Set NEARAX_RUN_VMEX=1 for live VMEX tests.")
def test_qh_released_m1_well_against_vmec(tmp_path):
    """Compare ordinary forward solves. The implicit gradient uses a held m=1 family."""
    executable = os.environ.get("NEARAX_VMEC_EXECUTABLE")
    if not executable:
        pytest.skip("Set NEARAX_VMEC_EXECUTABLE to compare the QH magnetic well.")
    import vmex

    values = []
    step = 1.569e-4
    for idx, shift in enumerate((0.0, step, -step)):
        solution = solve_configuration("qh", nphi=31, etabar=1.569 + shift, p2=-6e5, sG=-1, spsi=-1)
        name = f"qh{idx}"
        path = tmp_path / f"input.{name}"
        nax.to_vmec(
            solution,
            path,
            r=0.04,
            ntheta=16,
            mpol=4,
            ntor=3,
            ntor_max=3,
            coefficient_tolerance=0.0,
            parameters={"ns_array": (7,), "ftol_array": (1e-22,), "niter_array": (14000,)},
        )
        subprocess.run([executable, path.name], cwd=tmp_path, check=True, timeout=90)
        with netcdf_file(tmp_path / f"wout_{name}.nc", mmap=False) as dataset:
            assert int(dataset.variables["ier_flag"].data) == 0
            vp = np.abs(dataset.variables["vp"].data[1:])
        assert vp.shape == (6,)
        well = 1 - (3 * vp[-1] - vp[-2]) / (3 * vp[0] - vp[1])
        eq = vmex.optimize.solve_equilibrium(
            vmex.VmecInput.from_file(path), hold_m1=False, raise_on_max_iterations=True
        )
        forward = float(vmex.optimize.magnetic_well(eq.state, eq.runtime))
        np.testing.assert_allclose(forward, well, rtol=1e-7, atol=0)
        values.append((forward, well))
    derivative = (np.array(values[1]) - np.array(values[2])) / (2 * step)
    assert abs(derivative[1]) > 1e-3
    np.testing.assert_allclose(derivative[0], derivative[1], rtol=1e-4, atol=0)


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.skipif(not RUN_VMEX, reason="Set NEARAX_RUN_VMEX=1 for live VMEX tests.")
def test_finite_beta_spline_qi_r3_improves_axis_field_over_r2():
    """On a finite-beta full-spline QI equilibrium, r3 cancels the O(r^2) axis |B| shift."""

    import vmex

    kwargs = dict(
        rc=(1.0, 0.0, -0.37537291, 0.0, 0.06404308, 0.0, -0.00572616),
        zs=(0.0, 0.0, -0.25548563, 0.0, 0.05035951, 0.0, -0.00445664),
        nfp=1,
        B0_spline=(1.16, 1.113137, 1.0, 0.886863, 0.84),
        d_over_curvature_spline=(0.594653, 0.5609, 0.580037, 0.580613, 0.579437),
        omn_method="non-zone-fourier",
        k_buffer=1,
        inflection_modes=(6, 1),
        X2c_spline=(
            2.531864,
            2.263564,
            0.56826,
            0.474783,
            0.418554,
            0.009073,
            -0.083857,
            -0.680857,
            0.517059,
            -1.455744,
        ),
        X2s_spline=(
            0.226411,
            -1.456218,
            -1.540196,
            -0.699002,
            -0.65676,
            -0.399643,
            0.145003,
            0.338669,
            0.043716,
            0.056297,
            0.271318,
        ),
        p2=-2.5e5,
        nphi=101,
    )
    errors = {}
    for order in ("r2", "r3"):
        sol = nax.Qic(**kwargs, order=order)
        problem = nax.to_vmex_problem(
            sol,
            r=0.0125,
            ntheta=36,
            mpol=8,
            ntor=32,
            ns_array=(17, 33),
            ftol=1e-16,
            max_iterations=15000,
            multigrid=True,
            qs_surfaces=(),
        )
        res = vmex.solve_multigrid(problem.input, raise_on_max_iterations=True)
        wout = vmex.wout_from_result(problem.input, res)
        b0_vmex = np.array([float(vmex.axis_field(wout, float(p))) for p in np.asarray(sol.phi)])
        errors[order] = float(np.max(np.abs(b0_vmex - np.asarray(sol.qi.B0))))
        assert abs(-float(wout.iotaf[0]) - float(sol.iota)) < 1e-3
    assert errors["r3"] < 1e-4
    assert errors["r2"] / errors["r3"] > 100.0
