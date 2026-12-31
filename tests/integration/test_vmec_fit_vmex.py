"""Live VMEX round trips: near-axis field to equilibrium and back with ``nearax.from_vmec``."""

import os

import jax
import numpy as np
import pytest

import nearax as nax

pytestmark = [
    pytest.mark.integration,
    pytest.mark.slow,
    pytest.mark.skipif(
        os.environ.get("NEARAX_RUN_VMEX") != "1", reason="Set NEARAX_RUN_VMEX=1 for live VMEX."
    ),
]


def _errors(fit, exact):
    q = fit.solution
    pairs = dict(
        B0=(q.B0, exact.B0),
        etabar=(q.etabar, exact.etabar),
        iota=(fit.iota, exact.iota),
        solution_iota=(q.iota, exact.iota),
        elongation=(fit.elongation, exact.elongation),
        B20=(fit.mean("B20"), exact.B20_mean),
        B2c=(q.B2c, exact.B2c),
    )
    return {name: float(np.max(np.abs(np.subtract(*pair)))) for name, pair in pairs.items()}


@pytest.mark.parametrize(
    "name", ["r2 section 5.1", "r2 section 5.3", "r2 section 5.4"], ids=["qa", "qa_beta", "qh"]
)
def test_round_trip_errors_fall_as_r_squared(name, tmp_path):
    """The exported field comes back from VMEX with errors that fall as r**2."""

    vmex = pytest.importorskip("vmex")
    exact = nax.Qsc.from_paper(name, nphi=61, order=2)
    errors = []
    for r in (0.1, 0.05, 0.025):
        path = tmp_path / "input.case"
        controls = dict(
            ns_array=(13, 25, 51), ftol_array=(1e-10, 1e-12, 1e-15), niter_array=(3000, 4000, 12000)
        )
        nax.to_vmec(exact, path, r=r, ntheta=32, mpol=8, ntor=8, parameters=controls)
        deck = vmex.VmecInput.from_file(path)
        wout = vmex.wout_from_result(deck, vmex.solve_multigrid(deck))
        fit = nax.from_vmec(wout)
        errors.append(_errors(fit, exact))
        assert int(fit.solution.helicity) == int(exact.helicity)
        # Current and pressure per unit flux are inputs of VMEC, so only B0 enters here.
        for field in ("I2", "p2"):
            expected = getattr(exact, field) * fit.solution.B0 / exact.B0
            np.testing.assert_allclose(getattr(fit.solution, field), expected, rtol=1e-6, atol=1e-9)
    coarse, fine = (
        {key: np.log2(a[key] / b[key]) for key in a}
        for a, b in zip(errors[:2], errors[1:], strict=True)
    )
    print(name, errors, coarse, fine)
    for key in ("B0", "etabar", "iota", "elongation"):
        assert fine[key] > 1.5, (key, fine)
    # The mesh error of VMEC in |B| is divided by r**2 and gives B20 a floor near 0.01 T/m^2.
    assert coarse["B20"] > 1.5
    assert max(errors[2]["B20"], errors[2]["B2c"]) < 0.02
    assert errors[2]["etabar"] < 2e-3 * exact.etabar
    assert errors[2]["solution_iota"] < 1e-3 * abs(exact.iota)


def test_solved_state_and_wout_agree_and_the_fit_is_differentiable(tmp_path):
    """The state gives the profiles of its wout, and d(etabar)/d(flux) matches differences."""

    vmex = pytest.importorskip("vmex")
    exact = nax.Qsc.from_paper("r2 section 5.1", nphi=61, order=2)
    problem = nax.to_vmex_problem(
        exact, r=0.05, ntheta=24, mpol=6, ntor=6, ns_array=(13, 25), ftol=1e-13, qs_surfaces=()
    )
    options = dict(s_max=0.9, skip=2)
    solved = problem.solve()
    fit = nax.from_vmec(solved, **options)
    state = solved.solution.state
    wout = vmex.wout_from_state(inp=problem.input, state=state, fsqr=0.0, fsqz=0.0, fsql=0.0)
    vmex.write_wout(tmp_path / "wout_case.nc", wout)
    read = nax.from_vmec(tmp_path / "wout_case.nc", **options)
    for name in ("B0", "B1c", "B1s", "B20", "B2c", "elongation", "iota", "d2_volume_d_psi2"):
        a, b = getattr(fit, name), getattr(read, name)
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-3, err_msg=name)

    def etabar(scale):
        parameters = problem.parameters
        parameters = parameters.__class__(
            **{**vars(parameters), "rbc": parameters.rbc.at[problem.ntor + 1, 1].multiply(scale)}
        )
        return nax.from_vmec(problem.solve(parameters), **options).solution.etabar

    step = 1e-3
    difference = (etabar(1 + step) - etabar(1 - step)) / (2 * step)
    np.testing.assert_allclose(jax.grad(etabar)(1.0), difference, rtol=1e-3)
