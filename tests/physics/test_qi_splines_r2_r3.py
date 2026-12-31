"""Physics, validation, and autodiff tests for periodic QI splines and r2/r3 QI tools."""

import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.interpolate import make_interp_spline

import nearax as nax
from nearax import cli
from nearax.second_order import _qi_dB0_safe, _solve_given_X2

jax.config.update("jax_enable_x64", True)

# Smooth nfp=1 QI axis with near-zero turning-point residual.
NFP1_BASE = dict(
    rc=(1.0, 0.0, -0.37537291, 0.0, 0.06404308, 0.0, -0.00572616),
    zs=(0.0, 0.0, -0.25548563, 0.0, 0.05035951, 0.0, -0.00445664),
    nfp=1,
    B0_spline=(1.16, 1.113137, 1.0, 0.886863, 0.84),
    d_over_curvature_spline=(0.594653, 0.5609, 0.580037, 0.580613, 0.579437),
    omn_method="non-zone-fourier",
    k_buffer=1,
    inflection_modes=(6, 1),
    nphi=81,
)

# Multi-period nfp=2 QI axis with nonzero turning-point residual.
NFP2_BASE = dict(
    rc=(1.0, 0.0, -0.08919001, 0.0, 0.00907321, 0.0, -0.00050709),
    zs=(0.0, 0.0, -0.07985551, 0.0, 0.01101335, 0.0, -0.00031790),
    nfp=2,
    B0_vals=(1.0, 0.16),
    d_over_curvature_spline=(0.46, 0.56, 0.64, 0.56, 0.46),
    omn_method="simple-fourier",
    k_buffer=2,
    inflection_modes=(6, 1),
    nphi=81,
)


@pytest.mark.parametrize("n_knots", [3, 5, 8])
def test_even_periodic_spline_matches_scipy_k7(n_knots: int) -> None:
    rng = np.random.default_rng(100 + n_knots)
    values = rng.normal(loc=1.0, scale=0.25, size=n_knots)
    period = 2 * (n_knots - 1)
    full_knots = np.arange(period + 1, dtype=float)
    full_vals = np.concatenate([values, values[-2::-1]])
    ref = make_interp_spline(full_knots, full_vals, k=7, bc_type="periodic")

    x = np.linspace(0.0, period, 137, endpoint=False)
    actual = np.asarray(nax.even_periodic_spline(values, x))
    np.testing.assert_allclose(actual, ref(x), rtol=1e-12, atol=1e-12)
    # Exact symmetry f(period - x) = f(x) and exact knot interpolation
    np.testing.assert_allclose(
        np.asarray(nax.even_periodic_spline(values, period - x)), actual, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(nax.even_periodic_spline(values, np.arange(n_knots, dtype=float))),
        values,
        rtol=1e-12,
        atol=1e-12,
    )
    # Periodicity across arbitrary positive and negative period shifts
    for shift in (1, 3, 5, -2, -7):
        shifted = np.asarray(nax.even_periodic_spline(values, x + shift * period))
        np.testing.assert_allclose(shifted, actual, rtol=1e-12, atol=1e-12)
    # Scalar and ND inputs + jax.grad over scalar x
    x0 = 0.37
    scalar_val = nax.even_periodic_spline(values, x0)
    assert scalar_val.shape == ()
    np.testing.assert_allclose(float(scalar_val), float(ref(x0)), rtol=1e-12, atol=1e-12)
    grid2d = np.array([[x0, x0 + 3 * period], [x0 - 5 * period, x0 + 10 * period]])
    out2d = np.asarray(nax.even_periodic_spline(values, grid2d))
    assert out2d.shape == (2, 2)
    np.testing.assert_allclose(out2d, float(ref(x0)), rtol=1e-12, atol=1e-12)
    grad_scalar = float(jax.grad(lambda t: nax.even_periodic_spline(values, t))(x0))
    np.testing.assert_allclose(grad_scalar, float(ref.derivative(1)(x0)), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("n_knots", [1, 3, 6])
def test_odd_periodic_spline_matches_scipy_k7(n_knots: int) -> None:
    rng = np.random.default_rng(200 + n_knots)
    values = rng.normal(loc=0.0, scale=0.4, size=n_knots)
    half = n_knots + 1
    period = 2 * half
    full_knots = np.arange(period + 1, dtype=float)
    full_vals = np.concatenate([[0.0], values, [0.0], -values[::-1], [0.0]])
    ref = make_interp_spline(full_knots, full_vals, k=7, bc_type="periodic")

    x = np.linspace(0.0, period, 137, endpoint=False)
    actual = np.asarray(nax.odd_periodic_spline(values, x))
    np.testing.assert_allclose(actual, ref(x), rtol=1e-12, atol=1e-12)
    # Odd symmetry f(period - x) = -f(x) and zeros at 0 and half-period
    np.testing.assert_allclose(
        np.asarray(nax.odd_periodic_spline(values, period - x)), -actual, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(nax.odd_periodic_spline(values, np.array([0.0, float(half)]))), 0.0, atol=1e-13
    )
    np.testing.assert_allclose(
        np.asarray(nax.odd_periodic_spline(values, np.arange(1, n_knots + 1, dtype=float))),
        values,
        rtol=1e-12,
        atol=1e-12,
    )
    # Periodicity far from the base interval (including large positive/negative shifts)
    for shift in (1, 3, 5, -2, -10):
        shifted = np.asarray(nax.odd_periodic_spline(values, x + shift * period))
        np.testing.assert_allclose(shifted, actual, rtol=1e-12, atol=1e-12)
    # Scalar and ND inputs + jax.grad over scalar x
    x0 = 0.63
    scalar_val = nax.odd_periodic_spline(values, x0)
    assert scalar_val.shape == ()
    np.testing.assert_allclose(float(scalar_val), float(ref(x0)), rtol=1e-12, atol=1e-12)
    grid2d = np.array([[x0, x0 + 5 * period], [x0 - 4 * period, x0 + 10 * period]])
    out2d = np.asarray(nax.odd_periodic_spline(values, grid2d))
    assert out2d.shape == (2, 2)
    np.testing.assert_allclose(out2d, float(ref(x0)), rtol=1e-12, atol=1e-12)
    grad_scalar = float(jax.grad(lambda t: nax.odd_periodic_spline(values, t))(x0))
    np.testing.assert_allclose(grad_scalar, float(ref.derivative(1)(x0)), rtol=1e-10, atol=1e-10)


def test_periodic_splines_explicit_far_shifts() -> None:
    # Explicit regression for large positive/negative coordinate offsets
    vals_even = np.array([1.0, 0.8, 0.5, 0.6, 0.9, 1.1])  # period = 10
    vals_odd = np.array([0.5, 0.2, -0.3, -0.1])  # period = 10
    pts_10 = np.array([1.0, 41.0, -39.0, 81.0, -79.0])
    out_even = np.asarray(nax.even_periodic_spline(vals_even, pts_10))
    out_odd = np.asarray(nax.odd_periodic_spline(vals_odd, pts_10))
    np.testing.assert_allclose(out_even, vals_even[1], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out_odd, vals_odd[0], rtol=1e-12, atol=1e-12)


def test_bounce_distance_spread_improves_to_r3_at_target_B2c_qi() -> None:
    # First-principles verification: equal bounce distance across field lines at O(r^2)
    # requires B2c_qi = (1/4) d/dvarphi (B0^2 d^2 / B0').
    eps_b, d0, b_bounce = 0.15, 0.4, 1.02

    def b_field(
        phi: np.ndarray, theta: np.ndarray, r: float, scale: float, b2s_amp: float = 0.2
    ) -> np.ndarray:
        b0 = 1.0 - eps_b * np.cos(phi)
        d = d0 * np.sin(phi)
        # Analytical (1/4) d/dvarphi (B0^2 d^2 / B0') = (d0^2 / (4 eps_b)) d/dvarphi (B0^2 sin phi)
        db0 = eps_b * np.sin(phi)
        b2c_target = (d0**2 / (4.0 * eps_b)) * (2.0 * b0 * db0 * np.sin(phi) + b0**2 * np.cos(phi))
        b2s_odd = b2s_amp * np.sin(phi)
        return (
            b0
            + r * b0 * d * np.cos(theta)
            + (r**2) * (scale * b2c_target * np.cos(2.0 * theta) + b2s_odd * np.sin(2.0 * theta))
        )

    def bounce_spread(r: float, scale: float, b2s_amp: float = 0.2) -> float:
        thetas = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
        phi_guess = float(np.arccos((1.0 - b_bounce) / eps_b))
        # Solve B(phi, theta) = b_bounce near +phi_guess and -phi_guess by Newton's method.
        roots = []
        for sign in (-1.0, 1.0):
            phi = np.full_like(thetas, sign * phi_guess)
            h = 1e-7
            for _ in range(12):
                f = b_field(phi, thetas, r, scale, b2s_amp=b2s_amp) - b_bounce
                df = (
                    b_field(phi + h, thetas, r, scale, b2s_amp=b2s_amp)
                    - b_field(phi - h, thetas, r, scale, b2s_amp=b2s_amp)
                ) / (2.0 * h)
                phi = phi - f / df
            roots.append(phi)
        lengths = roots[1] - roots[0]
        return float(np.max(lengths) - np.min(lengths))

    radii = (0.04, 0.02, 0.01)
    spreads = {scale: [bounce_spread(r, scale) for r in radii] for scale in (0.0, 1.0, 2.0)}

    # Unshaped (0) and over-shaped (2x target) scale as O(r^2): halving r shrinks spread by ~4x.
    for scale in (0.0, 2.0):
        ratio = spreads[scale][1] / spreads[scale][2]
        assert ratio == pytest.approx(4.0, rel=0.08)

    # Target B2c_qi cancels the O(r^2) spread (halving r shrinks spread by > 8x, O(r^3) or better).
    ratio_target = spreads[1.0][1] / spreads[1.0][2]
    assert ratio_target > 8.0
    assert spreads[1.0][2] < spreads[0.0][2] / 25.0

    # With B2s_qi = 0, stellarator symmetry cancels O(r^3) too, reaching O(r^4) (~16x per halving).
    pure_target = [bounce_spread(r, 1.0, b2s_amp=0.0) for r in radii]
    assert pure_target[1] / pure_target[2] == pytest.approx(16.0, rel=0.05)


def test_spline_and_qic_input_validation() -> None:
    with pytest.raises(ValueError, match="at least two"):
        nax.even_periodic_spline([1.0], [0.0])
    with pytest.raises(ValueError, match="at least two"):
        nax.even_periodic_spline([[1.0, 2.0]], [0.0])
    with pytest.raises(ValueError, match="at least one"):
        nax.odd_periodic_spline([], [0.0])
    with pytest.raises(ValueError, match="at least one"):
        nax.odd_periodic_spline([[1.0]], [0.0])

    # Missing B0, mutual exclusion, empty arrays, and nested 2D arrays in Qic.
    axis_kw = dict(rc=(1.0, 0.0, -0.2), zs=(0.0, 0.0, 0.2), nfp=1, nphi=31)
    with pytest.raises(ValueError, match="One of B0_vals or B0_spline"):
        nax.Qic(**axis_kw)
    with pytest.raises(ValueError, match="Specify either B0_vals or B0_spline"):
        nax.Qic(**axis_kw, B0_vals=(1.0, 0.1), B0_spline=(1.1, 0.9))
    with pytest.raises(ValueError, match="Specify either X2c_vals or X2c_spline"):
        nax.Qic(**axis_kw, B0_vals=(1.0, 0.1), X2c_vals=(0.0,), X2c_spline=(0.1,))
    with pytest.raises(ValueError, match="do not prescribe them"):
        nax.Qic(**axis_kw, B0_vals=(1.0, 0.1), X2s_vals=0.1, qi_X2_knots=4)
    with pytest.raises(ValueError, match="Specify either X2s_vals or X2s_spline"):
        nax.Qic(**axis_kw, B0_vals=(1.0, 0.1), X2s_vals=(0.0,), X2s_spline=(0.1, 0.1))

    for bad_kw, msg in (
        (dict(B0_vals=()), "B0_vals"),
        (dict(B0_vals=[[1.0, 0.1]]), "B0_vals"),
        (dict(B0_spline=()), "B0_spline"),
        (dict(B0_spline=(1.0,)), "B0_spline"),
        (dict(B0_spline=[[1.0, 1.1]]), "B0_spline"),
        (dict(B0_vals=(1.0, 0.1), d_svals=()), "d_svals"),
        (dict(B0_vals=(1.0, 0.1), d_svals=[[0.0]]), "d_svals"),
        (dict(B0_vals=(1.0, 0.1), d_over_curvature=()), "d_over_curvature"),
        (dict(B0_vals=(1.0, 0.1), d_over_curvature=[[0.5]]), "d_over_curvature"),
        (dict(B0_vals=(1.0, 0.1), d_over_curvature_spline=(0.5,)), "d_over_curvature_spline"),
        (dict(B0_vals=(1.0, 0.1), X2c_vals=()), "X2c_vals"),
        (dict(B0_vals=(1.0, 0.1), X2c_vals=[[0.0]]), "X2c_vals"),
        (dict(B0_vals=(1.0, 0.1), X2c_spline=()), "X2c_spline"),
        (dict(B0_vals=(1.0, 0.1), X2c_spline=[[0.1]]), "X2c_spline"),
        (dict(B0_vals=(1.0, 0.1), X2s_vals=()), "X2s_vals"),
        (dict(B0_vals=(1.0, 0.1), X2s_vals=[[0.0]]), "X2s_vals"),
        (dict(B0_vals=(1.0, 0.1), X2s_spline=()), "X2s_spline"),
        (dict(B0_vals=(1.0, 0.1), X2s_spline=(0.1,)), "X2s_spline"),
        (dict(B0_vals=(1.0, 0.1), X2s_spline=[[0.1, 0.2]]), "X2s_spline"),
    ):
        with pytest.raises(ValueError, match=msg):
            nax.Qic(**axis_kw, **bad_kw)

    # Non-Qic and r1 rejection
    qsc_sol = nax.Qsc.from_paper("r1 section 5.1", nphi=31)
    for fn in (
        nax.qi_turning_point_consistency,
        nax.evaluate_qi_X2,
        nax.project_qi_X2_splines,
        nax.qi_second_order_diagnostics,
    ):
        with pytest.raises(ValueError, match="Qic"):
            fn(qsc_sol)

    qi_r1 = nax.Qic(**NFP1_BASE, order="r1")
    with pytest.raises(ValueError, match="second-order"):
        nax.qi_second_order_diagnostics(qi_r1)
    for bad_kw in (
        dict(n_knots_c=0),
        dict(n_knots_c=True),
        dict(n_knots_c=200),
        dict(n_knots_s=1),
        dict(n_knots_s=False),
        dict(n_knots_s=200),
    ):
        with pytest.raises(ValueError, match="n_knots"):
            nax.project_qi_X2_splines(qi_r1, **bad_kw)

    # Degenerate flat B0 rejected cleanly across all four second-order QI helpers
    flat_qi_r2 = nax.Qic(
        rc=(1.0, 0.0, -0.2),
        zs=(0.0, 0.0, 0.2),
        nfp=1,
        B0_spline=(1.0, 1.0, 1.0),
        d_over_curvature=0.5,
        omn_method="simple-fourier",
        order="r2",
        nphi=31,
    )
    for fn in (
        nax.qi_turning_point_consistency,
        nax.evaluate_qi_X2,
        nax.project_qi_X2_splines,
        nax.qi_second_order_diagnostics,
    ):
        with pytest.raises(ValueError, match="non-constant B0"):
            fn(flat_qi_r2)
    with pytest.raises(ValueError, match="vanishes on a grid node"):
        _qi_dB0_safe(
            jnp.array([1.0, 2.0, 1.0]),
            jnp.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        )

    # AD/JIT safety: guarded denominator stays finite under jax.grad even on flat B0
    def traced_tp_res(amp: jax.Array) -> jax.Array:
        s = nax.Qic(
            rc=(1.0, 0.0, -0.2),
            zs=(0.0, 0.0, 0.2),
            nfp=1,
            B0_vals=jnp.array([1.0, amp]),
            d_over_curvature=0.5,
            omn_method="simple-fourier",
            order="r1",
            nphi=31,
        )
        return nax.qi_turning_point_consistency(s)[1]

    val_flat, grad_flat = jax.value_and_grad(traced_tp_res)(jnp.asarray(0.0))
    assert np.isfinite(float(val_flat))
    assert np.isfinite(float(grad_flat))


def test_b0_spline_and_full_spline_qic_vacuum_and_finite_beta() -> None:
    b0_knots = np.array(
        [1.16, 1.0 + 0.16 * np.cos(np.pi / 4), 1.0, 1.0 - 0.16 * np.cos(np.pi / 4), 0.84]
    )
    sol_sp = nax.Qic(**NFP1_BASE | {"B0_spline": b0_knots, "order": "r2"})
    sol_cos = nax.Qic(
        **{k: v for k, v in NFP1_BASE.items() if k != "B0_spline"}
        | {"B0_vals": (1.0, 0.16), "order": "r2"}
    )
    assert float(sol_sp.inputs.B0) == pytest.approx(1.0, abs=1e-14)
    np.testing.assert_allclose(np.asarray(sol_sp.B0), np.asarray(sol_cos.B0), rtol=1e-4, atol=1e-4)

    for p2 in (0.0, -2.5e5):
        sol_r1 = nax.Qic(**NFP1_BASE, p2=p2, order="r1")
        xc_sp, xs_sp = nax.project_qi_X2_splines(sol_r1, n_knots_c=24, n_knots_s=25)
        sol_r2 = nax.Qic(**NFP1_BASE, X2c_spline=xc_sp, X2s_spline=xs_sp, p2=p2, order="r2")
        sol_r3 = nax.Qic(**NFP1_BASE, qi_X2_knots=24, p2=p2, order="r3")
        np.testing.assert_array_equal(sol_r3.inputs.X2c_spline, xc_sp)
        np.testing.assert_array_equal(sol_r3.inputs.X2s_spline, xs_sp)
        assert float(nax.second_order_residuals(sol_r2).maximum_absolute) < 1e-10
        assert float(sol_r3.third_order.flux_constraint_residual) < 1e-6
        qd = nax.qi_second_order_diagnostics(sol_r3)
        assert float(qd.turning_point_residual) < 1e-8
        assert float(qd.B2c_qi_deviation_max) < 0.2
        assert float(qd.B20_even_symmetry_error_max) < 1e-3
        assert float(qd.B2s_qi_odd_symmetry_error_max) < 1e-3
        if p2 != 0.0:
            assert float(jnp.max(jnp.abs(sol_r3.beta_0))) > 0.1
            assert float(jnp.max(jnp.hypot(sol_r3.beta_1c, sol_r3.beta_1s))) > 1.0


def test_evaluate_qi_X2_warning_and_project_splines() -> None:
    sol_r1 = nax.Qic(**NFP1_BASE, order="r1")
    tp_vals, tp_res = nax.qi_turning_point_consistency(sol_r1)
    assert tp_vals.shape == (2,)
    assert float(tp_res) < 1e-9

    # Analytical (X2c, X2s) satisfies the second-order QI B2c_qi condition to machine precision.
    X2c, X2s = nax.evaluate_qi_X2(sol_r1, X2s_qi=0.05)
    fields, report, _ = _solve_given_X2(sol_r1, X2s, X2c)
    assert bool(report.converged)
    sol_exact = replace(sol_r1, second_order=SimpleNamespace(**fields))
    qd_exact = nax.qi_second_order_diagnostics(sol_exact)
    assert float(qd_exact.B2c_qi_deviation_max) < 1e-11

    # Spline projection via lstsq reduces B2c_qi_deviation_max cleanly as knot count increases.
    devs = []
    for nc in (8, 16, 24):
        xc_sp, xs_sp = nax.project_qi_X2_splines(sol_r1, n_knots_c=nc, n_knots_s=nc + 1)
        sol_sp = nax.Qic(**NFP1_BASE, X2c_spline=xc_sp, X2s_spline=xs_sp, order="r2")
        devs.append(float(nax.qi_second_order_diagnostics(sol_sp).B2c_qi_deviation_max))
    assert devs[2] < devs[1] < devs[0] < 0.7

    # Large turning-point residual triggers a concrete UserWarning in evaluate_qi_X2.
    sol_nfp2 = nax.Qic(**NFP2_BASE, order="r1")
    with pytest.warns(UserWarning, match="Large QI turning-point residual"):
        nax.evaluate_qi_X2(sol_nfp2)


def test_jax_grad_through_all_qi_splines_and_project_lstsq() -> None:
    def loss(params: jax.Array) -> jax.Array:
        sol = nax.Qic(
            rc=(1.0, 0.0, -0.37537291, 0.0, 0.06404308, 0.0, -0.00572616),
            zs=(0.0, 0.0, -0.25548563, 0.0, 0.05035951, 0.0, -0.00445664),
            nfp=1,
            B0_spline=params[:3],
            d_over_curvature_spline=params[3:6],
            omn_method="non-zone-fourier",
            k_buffer=1,
            inflection_modes=(6, 1),
            X2c_spline=params[6:8],
            X2s_spline=params[8:11],
            p2=-1.0e5,
            order="r2",
            nphi=51,
        )
        qd = nax.qi_second_order_diagnostics(sol)
        return sol.B20_variation + 0.1 * qd.B2c_qi_deviation_max + 0.05 * qd.turning_point_residual

    p0 = jnp.array([1.15, 1.0, 0.85, 0.58, 0.58, 0.58, 0.4, -0.2, 0.1, -0.3, 0.05])
    grad_ad = np.asarray(jax.grad(loss)(p0))
    assert np.all(np.isfinite(grad_ad))
    eps = 1e-6
    grad_fd = np.zeros_like(grad_ad)
    for i in range(p0.size):
        step = jnp.zeros_like(p0).at[i].set(eps)
        grad_fd[i] = float((loss(p0 + step) - loss(p0 - step)) / (2 * eps))
    np.testing.assert_allclose(grad_ad, grad_fd, rtol=1e-4, atol=1e-5)

    # Differentiability through rank-safe lstsq in project_qi_X2_splines
    def proj_loss(d_knots: jax.Array) -> jax.Array:
        s1 = nax.Qic(**NFP1_BASE | {"d_over_curvature_spline": d_knots, "nphi": 51}, order="r1")
        xc, xs = nax.project_qi_X2_splines(s1, n_knots_c=6, n_knots_s=7)
        return jnp.sum(xc**2) + jnp.sum(xs**2)

    d0 = jnp.array(NFP1_BASE["d_over_curvature_spline"])
    g_proj = np.asarray(jax.grad(proj_loss)(d0))
    assert np.all(np.isfinite(g_proj))
    g_fd = np.zeros_like(g_proj)
    for i in range(d0.size):
        step = jnp.zeros_like(d0).at[i].set(1e-6)
        g_fd[i] = float((proj_loss(d0 + step) - proj_loss(d0 - step)) / 2e-6)
    np.testing.assert_allclose(g_proj, g_fd, rtol=1e-4, atol=1e-5)


def test_cli_toml_full_spline_qic_and_qi_r2_diagnostics(tmp_path, monkeypatch, capsys) -> None:
    path = tmp_path / "spline_qi.toml"
    path.write_text(
        """
[equilibrium]
kind = "qic"
order = "r3"
nphi = 81
p2 = -150000.0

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
"""
    )
    monkeypatch.setattr(sys, "argv", ["nearax", str(path), "--set", "diagnostics.qi_r2=true"])
    cli.run()
    summary = json.loads(capsys.readouterr().out)
    assert "qi_r2" in summary
    for key in (
        "B2c_qi_deviation_max",
        "turning_point_residual",
        "B20_even_symmetry_error_max",
        "B2s_qi_odd_symmetry_error_max",
    ):
        assert key in summary["qi_r2"]
    assert summary["qi_r2"]["turning_point_residual"] < 1e-8
    assert summary["flux_constraint_residual"] < 1e-6

    # CLI rejects mutual-exclusion conflicts and empty profile arrays before solving.
    bad = tmp_path / "bad_qi.toml"
    for text, pat in (
        (
            'kind = "qic"\nrc = [1.0, 0.0, -0.2]\nzs = [0.0, 0.0, 0.2]\n'
            "B0_vals = [1.0, 0.1]\nB0_spline = [1.1, 0.9]\n",
            "Specify either B0_vals or B0_spline",
        ),
        (
            'kind = "qic"\nrc = [1.0, 0.0, -0.2]\nzs = [0.0, 0.0, 0.2]\n'
            "B0_vals = [1.0, 0.1]\nX2c_vals = [0.0]\nX2c_spline = [0.1]\n",
            "Specify either X2c_vals or X2c_spline",
        ),
        (
            'kind = "qic"\nrc = [1.0, 0.0, -0.2]\nzs = [0.0, 0.0, 0.2]\n'
            "B0_vals = [1.0, 0.1]\nX2s_vals = [0.0]\nX2s_spline = [0.1, 0.2]\n",
            "Specify either X2s_vals or X2s_spline",
        ),
        (
            'kind = "qic"\nrc = [1.0, 0.0, -0.2]\nzs = [0.0, 0.0, 0.2]\nB0_vals = []\n',
            "B0_vals must be",
        ),
        (
            'kind = "qic"\nrc = [1.0, 0.0, -0.2]\nzs = [0.0, 0.0, 0.2]\n'
            "B0_vals = [1.0, 0.1]\nX2c_spline = []\n",
            "X2c_spline must be",
        ),
        (
            'kind = "qic"\nrc = [1.0, 0.0, -0.2]\nzs = [0.0, 0.0, 0.2]\n'
            "B0_vals = [1.0, 0.1]\nqi_X2_knots = 0\n",
            "qi_X2_knots must be",
        ),
    ):
        bad.write_text(text)
        monkeypatch.setattr(sys, "argv", ["nearax", str(bad)])
        with pytest.raises(SystemExit, match=pat):
            cli.run()


@pytest.mark.parametrize("deck", ("18_second_order_qi_splines", "19_finite_beta_qi_r2_r3"))
def test_example_decks_recompute_the_shaping(deck, monkeypatch, capsys) -> None:
    """A deck with ``qi_X2_knots`` gives the Python result, also after a changed amplitude."""
    path = Path(__file__).parents[2] / f"examples/{deck}.toml"
    knots = [0.6, 0.56, 0.58, 0.58, 0.58]
    options = ("equilibrium.nphi=81", "second_order.qi_X2_knots=8", "field_jet.enabled=false")
    settings = [*options, f"qi.d_over_curvature_spline={knots}"]
    monkeypatch.setattr(sys, "argv", ["nearax", str(path)] + [f"--set={s}" for s in settings])
    cli.run()
    summary = json.loads(capsys.readouterr().out)
    case = NFP1_BASE | dict(d_over_curvature_spline=knots, p2=-2.5e5 if deck[:2] == "19" else 0.0)
    expected = nax.Qic(**case, qi_X2_knots=8, order="r3")
    assert summary["r_singularity"] == pytest.approx(float(expected.r_singularity), rel=1e-10)


def test_seed_deck_keeps_its_transform_and_usable_radius(monkeypatch, capsys) -> None:
    """The finished design of example 20 gives the same solution at a lower resolution."""
    path = Path(__file__).parents[2] / "examples/20_qi_seed_search.toml"
    monkeypatch.setattr(sys, "argv", ["nearax", str(path), "--set=equilibrium.nphi=81"])
    cli.run()
    summary = json.loads(capsys.readouterr().out)
    assert summary["iota"] == pytest.approx(-0.636703, abs=1e-5)
    assert summary["r_singularity"] == pytest.approx(1.42038 * 0.0941646, rel=5e-3)
