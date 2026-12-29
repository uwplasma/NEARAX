"""Physics, spline, AD, and CLI tests for second- and third-order spline QI."""

from __future__ import annotations

import json
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.interpolate import make_interp_spline

import nearax as nax
from nearax import cli
from nearax.second_order import _solve_given_X2


@pytest.mark.parametrize("n_knots", (3, 5, 8))
def test_even_periodic_spline_matches_scipy_k7(n_knots: int) -> None:
    values = np.linspace(0.5, 0.9, n_knots) + 0.04 * np.cos(np.arange(n_knots))
    x_half = np.arange(n_knots, dtype=float)
    x_full = np.append(x_half, 2 * (n_knots - 1) - x_half[-2::-1])
    y_full = np.append(values, values[-2::-1])
    ref = make_interp_spline(x_full, y_full, bc_type="periodic", k=7)

    grid = np.linspace(0.0, 2 * (n_knots - 1), 131, endpoint=False) + 0.02
    actual = np.asarray(nax.even_periodic_spline(values, grid))
    np.testing.assert_allclose(actual, ref(grid), rtol=1e-13, atol=1e-13)
    # Exact period mean equals the trapezoidal knot average.
    expected_mean = (0.5 * values[0] + np.sum(values[1:-1]) + 0.5 * values[-1]) / (n_knots - 1)
    np.testing.assert_allclose(np.mean(actual), expected_mean, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("n_interior", (1, 3, 6))
def test_odd_periodic_spline_matches_scipy_k7(n_interior: int) -> None:
    values = np.array([0.12 * ((-1) ** k) + 0.03 * k for k in range(1, n_interior + 1)])
    half_period = n_interior + 1
    x_full = np.arange(0, 2 * half_period + 1, dtype=float)
    y_full = np.concatenate([[0.0], values, [0.0], -values[::-1], [0.0]])
    ref = make_interp_spline(x_full, y_full, bc_type="periodic", k=7)

    grid = np.linspace(0.0, 2 * half_period, 131, endpoint=False) + 0.02
    actual = np.asarray(nax.odd_periodic_spline(values, grid))
    np.testing.assert_allclose(actual, ref(grid), rtol=1e-13, atol=1e-13)
    endpoints = np.asarray(nax.odd_periodic_spline(values, np.array([0.0, float(half_period)])))
    np.testing.assert_allclose(endpoints, 0.0, atol=1e-14)
    # Odd symmetry: f(2L - x) == -f(x).
    mirrored = np.asarray(nax.odd_periodic_spline(values, 2 * half_period - grid))
    np.testing.assert_allclose(mirrored, -actual, rtol=1e-13, atol=1e-13)


def test_spline_and_qic_input_validation() -> None:
    with pytest.raises(ValueError, match="at least two"):
        nax.even_periodic_spline([1.0], [0.0])
    with pytest.raises(ValueError, match="at least one"):
        nax.odd_periodic_spline([], [0.0])
    with pytest.raises(ValueError, match="B0_vals or B0_spline"):
        nax.Qic(rc=(1.0, 0.0, -0.2), zs=(0.0, 0.0, 0.35), nfp=1, d_over_curvature=0.6)
    with pytest.raises(ValueError, match="B0_spline"):
        nax.Qic(
            rc=(1.0, 0.0, -0.2), zs=(0.0, 0.0, 0.35), nfp=1, B0_spline=[1.0], d_over_curvature=0.6
        )
    with pytest.raises(ValueError, match="X2c_spline"):
        nax.Qic(
            rc=(1.0, 0.0, -0.2),
            zs=(0.0, 0.0, 0.35),
            nfp=1,
            B0_vals=(1.0, 0.1),
            d_over_curvature=0.6,
            X2c_spline=[[0.1]],
        )
    qs = nax.Qsc.from_paper("r2 section 5.1", nphi=31, order="r2")
    with pytest.raises(ValueError, match="requires a Qic solution"):
        nax.qi_turning_point_consistency(qs)
    with pytest.raises(ValueError, match="second-order Qic solution"):
        nax.qi_second_order_diagnostics(qs)


def test_b0_spline_and_full_spline_qic_vacuum_and_finite_beta() -> None:
    rc = (1.0, 0.0, -0.37537291, 0.0, 0.06404308, 0.0, -0.00572616)
    zs = (0.0, 0.0, -0.25548563, 0.0, 0.05035951, 0.0, -0.00445664)
    b0_knots = (1.16, 1.113137, 1.0, 0.886863, 0.84)
    d_knots = (0.594653, 0.5609, 0.580037, 0.580613, 0.579437)
    x2c_knots = (0.8, 0.5, 0.2, -0.1, -0.3)
    x2s_knots = (0.2, -0.4, -0.3, -0.1, 0.1, 0.2)

    for p2 in (0.0, -2.5e5):
        sol2 = nax.Qic(
            rc=rc,
            zs=zs,
            nfp=1,
            B0_spline=b0_knots,
            d_over_curvature_spline=d_knots,
            omn_method="non-zone-fourier",
            k_buffer=1,
            inflection_modes=(6, 1),
            X2c_spline=x2c_knots,
            X2s_spline=x2s_knots,
            p2=p2,
            order="r2",
            nphi=111,
        )
        sol3 = nax.Qic(
            rc=rc,
            zs=zs,
            nfp=1,
            B0_spline=b0_knots,
            d_over_curvature_spline=d_knots,
            omn_method="non-zone-fourier",
            k_buffer=1,
            inflection_modes=(6, 1),
            X2c_spline=x2c_knots,
            X2s_spline=x2s_knots,
            p2=p2,
            order="r3",
            nphi=111,
        )
        assert float(nax.second_order_residuals(sol2).maximum_absolute) < 1e-11
        assert float(sol3.third_order.flux_constraint_residual) < 1e-9
        assert float(sol3.third_order.consistency_error) < 1e-9
        # B0 reference equals exact period average of B0(varphi).
        b0_avg = float(
            jnp.sum(sol3.qi.B0 * sol3.geometry.d_varphi_d_phi)
            / jnp.sum(sol3.geometry.d_varphi_d_phi)
        )
        np.testing.assert_allclose(float(sol3.inputs.B0), b0_avg, rtol=1e-11)

        qd = nax.qi_second_order_diagnostics(sol3)
        assert float(qd.B20_qi_deviation_max) < 1e-6
        assert float(qd.B2s_qi_deviation_max) < 1e-6
        if p2 == 0.0:
            np.testing.assert_allclose(sol3.beta_0, 0.0, atol=1e-14)
            np.testing.assert_allclose(sol3.beta_1c, 0.0, atol=1e-14)
            np.testing.assert_allclose(sol3.beta_1s, 0.0, atol=1e-14)
        else:
            assert float(jnp.max(jnp.abs(sol3.beta_0))) > 1e-2
            assert float(jnp.max(jnp.hypot(sol3.beta_1c, sol3.beta_1s))) > 1e-1


def test_evaluate_qi_X2_and_project_splines() -> None:
    rc = (1.0, 0.0, -0.37537291, 0.0, 0.06404308, 0.0, -0.00572616)
    zs = (0.0, 0.0, -0.25548563, 0.0, 0.05035951, 0.0, -0.00445664)
    d_knots = (0.594653, 0.5609, 0.580037, 0.580613, 0.579437)
    sol1 = nax.Qic(
        rc=rc,
        zs=zs,
        nfp=1,
        B0_vals=(1.0, 0.16),
        d_over_curvature_spline=d_knots,
        omn_method="non-zone-fourier",
        k_buffer=1,
        inflection_modes=(6, 1),
        order="r1",
        nphi=101,
    )
    tp_vals, tp_res = nax.qi_turning_point_consistency(sol1)
    assert tp_vals.shape == (2,)
    assert float(tp_res) < 1e-6

    X2c, X2s = nax.evaluate_qi_X2(sol1)
    fields, report, _ = _solve_given_X2(sol1, X2s, X2c)
    assert bool(report.converged)
    c2a, s2a = jnp.cos(2 * sol1.qi.alpha), jnp.sin(2 * sol1.qi.alpha)
    B2c_qi = fields["B2c"] * c2a + fields["B2s"] * s2a
    B0, d, D = sol1.qi.B0, sol1.qi.d, sol1.geometry.d_d_varphi
    target = 0.25 * (D @ (B0**2 * d**2 / (D @ B0)))
    assert float(jnp.max(jnp.abs(B2c_qi - target))) < 1e-7

    # Spline projection error decreases as knot count grows.
    errs = []
    for nk in (6, 12):
        xc_sp, xs_sp = nax.project_qi_X2_splines(sol1, n_knots_c=nk, n_knots_s=nk + 1)
        sol2 = nax.Qic(
            rc=rc,
            zs=zs,
            nfp=1,
            B0_vals=(1.0, 0.16),
            d_over_curvature_spline=d_knots,
            omn_method="non-zone-fourier",
            k_buffer=1,
            inflection_modes=(6, 1),
            X2c_spline=xc_sp,
            X2s_spline=xs_sp,
            order="r2",
            nphi=101,
        )
        errs.append(float(jnp.max(jnp.abs(sol2.X2c - X2c))))
    assert errs[1] < errs[0]

    with pytest.raises(ValueError, match="n_knots_c"):
        nax.project_qi_X2_splines(sol1, n_knots_c=0)
    with pytest.raises(ValueError, match="n_knots_s"):
        nax.project_qi_X2_splines(sol1, n_knots_s=1)


def test_spline_qic_r3_autodiff_and_vmap() -> None:
    rc = (1.0, 0.0, -0.2, 0.0)
    zs = (0.0, 0.0, 0.35, 0.0)

    def objective(params):
        b0_edge, d_mid, x2c_mid, x2s_edge, p2 = params
        b0_sp = jnp.stack((jnp.asarray(1.15), jnp.asarray(1.0), b0_edge))
        d_sp = jnp.stack((jnp.asarray(0.58), d_mid, jnp.asarray(0.58)))
        x2c_sp = jnp.stack((x2c_mid, jnp.asarray(0.02)))
        x2s_sp = jnp.stack((x2s_edge, jnp.asarray(0.0), jnp.asarray(-0.02)))
        sol = nax.Qic(
            rc=rc,
            zs=zs,
            nfp=1,
            B0_spline=b0_sp,
            d_over_curvature_spline=d_sp,
            omn_method="simple-fourier",
            k_buffer=2,
            X2c_spline=x2c_sp,
            X2s_spline=x2s_sp,
            p2=p2,
            order="r3",
            nphi=41,
        )
        qd = nax.qi_second_order_diagnostics(sol)
        return (
            jnp.mean(sol.B20**2)
            + qd.turning_point_residual
            + jnp.mean(sol.flux_constraint_coefficient**2)
        )

    point = jnp.asarray((0.88, 0.62, 0.05, 0.04, -1.5e5))
    step = jnp.asarray((1e-5, 1e-5, 1e-5, 1e-5, 50.0))
    fn = jax.jit(objective)
    fd = [(fn(point + h) - fn(point - h)) / (2 * h.sum()) for h in jnp.diag(step)]
    for diff in (jax.jacfwd, jax.jacrev):
        grad = jax.jit(diff(objective))(point)
        np.testing.assert_allclose(grad * step, jnp.asarray(fd) * step, rtol=1e-5, atol=1e-8)
    batch = jnp.stack((point, point + step))
    np.testing.assert_allclose(
        jax.jit(jax.vmap(objective))(batch), [fn(p) for p in batch], rtol=1e-11
    )


def test_cli_toml_full_spline_qic_and_qi_r2_diagnostics(tmp_path, monkeypatch, capsys) -> None:
    path = tmp_path / "spline_qi.toml"
    path.write_text(
        """
[equilibrium]
kind = "qic"
order = "r3"
nphi = 101
p2 = -200000.0

[axis]
rc = [1.0, 0.0, -0.37537291, 0.0, 0.06404308, 0.0, -0.00572616]
zs = [0.0, 0.0, -0.25548563, 0.0, 0.05035951, 0.0, -0.00445664]
nfp = 1

[qi]
B0_spline = [1.16, 1.113137, 1.0, 0.886863, 0.84]
d_over_curvature_spline = [0.594653, 0.5609, 0.580037, 0.580613, 0.579437]
omn_method = "non-zone-fourier"
k_buffer = 1
inflection_modes = [6, 1]

[second_order]
X2c_spline = [0.8, 0.5, 0.2, -0.1, -0.3]
X2s_spline = [0.2, -0.4, -0.3, -0.1, 0.1, 0.2]

[diagnostics]
qi_r2 = true
residuals = true
"""
    )
    monkeypatch.setattr(sys, "argv", ["nearax", str(path), "--set", "diagnostics.qi_r2=true"])
    cli.run()
    out = json.loads(capsys.readouterr().out)
    assert out["second_order_max_residual"] < 1e-11
    assert out["qi_r2"]["turning_point_residual"] < 1e-4
    assert out["qi_r2"]["B20_qi_deviation_max"] < 1e-5
