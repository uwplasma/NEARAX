"""Single-LU optimize_B2c, first-order sigma hoisting, and exact-QS / NaN-safe AD guards."""

from __future__ import annotations

from dataclasses import replace
from functools import partial

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import numpy as np
import pytest

import nearax as nax
from nearax import diagnostics as diagnostics_module
from nearax.diagnostics import _safe_complex_abs
from nearax.first_order import (
    _origin_weights,
    first_order_solution,
    sigma_from_state,
    sigma_residual,
    solve_sigma,
)
from nearax.geometry import _axis_geometry, _qi_axis
from nearax.models import QiInputs
from nearax.second_order import _safe_sqrt, solve_second_order
from nearax.solvers import implicit_dense_root

# Trailing zero modes keep nfourier=5 uniform so Qsc shares JIT caches across QS configs.
QA_PARAMS = dict(
    rc=(1.0, 0.155, 0.0102, 0.0, 0.0),
    zs=(0.0, 0.154, 0.0111, 0.0, 0.0),
    nfp=2,
    etabar=0.64,
    B2c=-0.00322,
    nphi=15,
)
QH_PARAMS = dict(
    rc=(1.0, 0.17, 0.01804, 0.001409, 5.877e-5),
    zs=(0.0, 0.1581, 0.01820, 0.001548, 7.772e-5),
    nfp=4,
    etabar=1.569,
    B2c=0.1348,
    nphi=15,
)
FINITE_BETA_PARAMS = dict(
    rc=(1.0, 0.09, 0.0, 0.0, 0.0),
    zs=(0.0, -0.09, 0.0, 0.0, 0.0),
    nfp=2,
    etabar=0.95,
    B2c=-0.7,
    B2s=0.12,
    I2=0.9,
    p2=-600000.0,
    nphi=15,
)
NONSYMMETRIC_PARAMS = dict(
    rc=(1.0, 0.12, 0.01, 0.0, 0.0),
    rs=(0.0, 0.02, -0.005, 0.0, 0.0),
    zc=(0.0, 0.015, 0.003, 0.0, 0.0),
    zs=(0.0, 0.11, 0.008, 0.0, 0.0),
    nfp=2,
    etabar=0.75,
    sigma0=0.25,
    B2c=-0.05,
    B2s=0.04,
    nphi=15,
)
CIRCULAR_AXIS = dict(rc=(1.0, 0.0, 0.0, 0.0, 0.0), zs=(0.0, 0.0, 0.0, 0.0, 0.0), nfp=2, nphi=15)
QI_BUFFER = dict(
    rc=(1.0, 0.0, -0.2),
    zs=(0.0, 0.0, 0.35),
    B0_vals=(1.0, 0.1),
    d_svals=(0.0, 1.08, 0.26, 0.46),
    omn_method="buffer",
    nphi=15,
)


def _reference_optimize_B2c(solution: nax.NearAxisSolution):
    """Independent 3-solve reference for B2c elimination using solve_second_order."""

    def with_b2c(b2c):
        return replace(
            solution,
            inputs=replace(solution.inputs, B2c=b2c),
            second_order=None,
            mercier=None,
            field_jet=None,
            singularity=None,
            third_order=None,
        )

    zero = solve_second_order(with_b2c(jnp.zeros_like(solution.inputs.B2c)))
    one = solve_second_order(with_b2c(jnp.ones_like(solution.inputs.B2c)))
    intercept = zero.B20
    response = one.B20 - intercept
    weights = solution.geometry.d_l_d_phi
    weight_sum = jnp.sum(weights)
    p_int = intercept - jnp.sum(weights * intercept) / weight_sum
    p_res = response - jnp.sum(weights * response) / weight_sum
    denom = jnp.sum(weights * p_res**2)
    num = jnp.sum(weights * p_int * p_res)
    optimum = -num / denom
    optimal = solve_second_order(with_b2c(optimum))
    return optimal, optimum, intercept, response, denom


@partial(jax.jit, static_argnames=("use_fast",))
def _opt_b2c_primal_and_grad(sol: nax.NearAxisSolution, *, use_fast: bool):
    def fn(etabar, sigma, iotaN):
        s = replace(sol, inputs=replace(sol.inputs, etabar=etabar), sigma=sigma, iotaN=iotaN)
        if use_fast:
            res = nax.optimize_B2c(s)
            loss = res.B2c_optimal + res.diagnostics.weighted_l2 + res.diagnostics.smooth_maximum
            aux = (
                res.B2c_optimal,
                res.affine_intercept,
                res.affine_response,
                res.projected_response_norm_squared,
                res.solution.B20,
                res.solution.X20,
                res.solution.Y20,
                res.affine_reconstruction_error,
                res.solution.linear_report.converged,
                nax.second_order_residuals(res.solution).maximum_absolute,
            )
            return loss, aux
        opt_sol, b2c_opt, intercept, response, denom = _reference_optimize_B2c(s)
        diag = nax.b20_diagnostics(opt_sol)
        loss = b2c_opt + diag.weighted_l2 + diag.smooth_maximum
        aux = (
            b2c_opt,
            intercept,
            response,
            denom,
            opt_sol.B20,
            opt_sol.X20,
            opt_sol.Y20,
            jnp.asarray(0.0),
            opt_sol.linear_report.converged,
            nax.second_order_residuals(opt_sol).maximum_absolute,
        )
        return loss, aux

    (_, aux), grads = jax.value_and_grad(fn, argnums=(0, 1, 2), has_aux=True)(
        sol.inputs.etabar, sol.sigma, sol.iotaN
    )
    return aux, grads


@pytest.mark.parametrize(
    "params",
    [QA_PARAMS, QH_PARAMS, FINITE_BETA_PARAMS, NONSYMMETRIC_PARAMS],
    ids=["qa", "qh", "finite_beta", "nonsymmetric"],
)
def test_optimize_B2c_single_lu_matches_reference_primal_and_grad(params):
    """Single-LU optimize_B2c matches independent 3-solve reference in primal, AD, and residuals."""

    sol = nax.Qsc(**params, order="r2")
    fast_aux, g_fast = _opt_b2c_primal_and_grad(sol, use_fast=True)
    ref_aux, g_ref = _opt_b2c_primal_and_grad(sol, use_fast=False)

    for fast_val, ref_val in zip(fast_aux[:7], ref_aux[:7], strict=True):
        np.testing.assert_allclose(fast_val, ref_val, rtol=1e-12, atol=1e-12)
    assert float(fast_aux[7]) < 1e-13
    assert bool(fast_aux[8])
    assert float(fast_aux[9]) < 1e-11
    for gf, gr in zip(g_fast, g_ref, strict=True):
        np.testing.assert_allclose(gf, gr, rtol=1e-11, atol=1e-11)


def test_optimize_B2c_single_lu_count_vmap_r3_and_monkeypatch(monkeypatch):
    """optimize_B2c factors once, supports vmap and r3, and honors _affine_B20 hook."""

    seed = nax.Qsc(**QA_PARAMS, order="r2")
    lu_calls = []
    orig_lu_factor = jsl.lu_factor

    def counting_lu_factor(matrix, *args, **kwargs):
        lu_calls.append(matrix.shape)
        return orig_lu_factor(matrix, *args, **kwargs)

    monkeypatch.setattr(jsl, "lu_factor", counting_lu_factor)
    result = jax.jit(nax.optimize_B2c)(seed)
    monkeypatch.setattr(jsl, "lu_factor", orig_lu_factor)

    nphi = QA_PARAMS["nphi"]
    assert lu_calls == [(2 * nphi, 2 * nphi)]
    np.testing.assert_allclose(result.B2c_optimal, nax.optimal_B2c_value(seed), rtol=1e-13)

    # vmap + reverse-mode AD over etabar matches independent 3-solve reference.
    etabars = jnp.asarray([0.58, 0.64, 0.70])

    def vmap_loss(etabar, *, fast: bool):
        s = replace(seed, inputs=replace(seed.inputs, etabar=etabar))
        if fast:
            res = nax.optimize_B2c(s)
            return res.B2c_optimal + res.diagnostics.weighted_l2
        opt_sol, b2c_opt, *_ = _reference_optimize_B2c(s)
        return b2c_opt + nax.b20_diagnostics(opt_sol).weighted_l2

    vals, grads = jax.jit(jax.vmap(jax.value_and_grad(lambda e: vmap_loss(e, fast=True))))(etabars)
    ref_vals, ref_grads = jax.jit(jax.vmap(jax.value_and_grad(lambda e: vmap_loss(e, fast=False))))(
        etabars
    )
    np.testing.assert_allclose(vals, ref_vals, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(grads, ref_grads, rtol=1e-11, atol=1e-11)

    # order='r3' recomputation on QA: solve_third_order updates order and optimize_B2c keeps r3.
    sol_r3 = nax.solve_third_order(seed)
    assert sol_r3.order == "r3"
    res_r3 = nax.optimize_B2c(sol_r3)
    assert res_r3.solution.third_order is not None and res_r3.solution.order == "r3"
    fresh = nax.solve_third_order(replace(res_r3.solution, third_order=None))
    np.testing.assert_allclose(
        res_r3.solution.flux_constraint_coefficient, fresh.flux_constraint_coefficient, rtol=1e-13
    )
    # Even if inputs.order was manually left at 2, optimize_B2c checks solution.third_order.
    mismatched = replace(sol_r3, inputs=replace(sol_r3.inputs, order=2))
    assert nax.optimize_B2c(mismatched).solution.third_order is not None

    # Degenerate monkeypatched _affine_B20 preserves input B2c gradient.
    monkeypatch.setattr(
        diagnostics_module,
        "_affine_B20",
        lambda s: (
            s.B20,
            jnp.full_like(s.B20, s.inputs.B2c),
            lambda b2c: replace(s, inputs=replace(s.inputs, B2c=b2c)),
        ),
    )

    def optima(x):
        s = replace(seed, inputs=replace(seed.inputs, B2c=x))
        return jnp.stack([nax.optimal_B2c_value(s), nax.optimize_B2c(s).B2c_optimal])

    np.testing.assert_allclose(jax.jit(jax.jacrev(optima))(jnp.asarray(0.0)), [1.0, 1.0])


def test_qi_hoisted_sigma_solve_matches_unhoisted_primal_and_grad():
    """Hoisted QI solve_sigma matches unhoisted sigma_residual in primal and reverse-mode AD."""

    buf_inputs = QiInputs(
        axis=_qi_axis(rc=QI_BUFFER["rc"], zs=QI_BUFFER["zs"], nfp=1, even_mode=2, odd_mode=1),
        B0_vals=jnp.asarray(QI_BUFFER["B0_vals"]),
        d_svals=jnp.asarray(QI_BUFFER["d_svals"]),
        d_over_curvature=jnp.asarray(0.0),
        delta=jnp.asarray(0.2 * jnp.pi),
        sigma0=jnp.asarray(0.0),
        I2=jnp.asarray(0.0),
        omn_method=QI_BUFFER["omn_method"],
        k_buffer=1,
        nphi=QI_BUFFER["nphi"],
        sG=1,
        spsi=1,
    )
    buf_geom = _axis_geometry(buf_inputs.axis, buf_inputs.nphi, qi_field=buf_inputs.field_strength)

    def qi_eval(d_svals, *, hoisted: bool):
        inputs = replace(buf_inputs, d_svals=d_svals)
        if hoisted:
            sigma, iota, report = solve_sigma(inputs, buf_geom)
        else:
            state, report = implicit_dense_root(
                lambda s: sigma_residual(s, inputs=inputs, geometry=buf_geom),
                jnp.zeros((inputs.nphi,)),
            )
            sigma = sigma_from_state(state, inputs.sigma0, _origin_weights(inputs, buf_geom))
            iota = state[0]
        sol = first_order_solution(inputs, buf_geom, sigma, iota, report)
        return sol.iota + 0.1 * sol.mean_elongation, sol

    d_svals = buf_inputs.d_svals
    (_, sol_h), grad_h = jax.jit(
        jax.value_and_grad(lambda d: qi_eval(d, hoisted=True), has_aux=True)
    )(d_svals)
    (_, sol_r), grad_r = jax.jit(
        jax.value_and_grad(lambda d: qi_eval(d, hoisted=False), has_aux=True)
    )(d_svals)
    np.testing.assert_allclose(sol_h.iota, sol_r.iota, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(sol_h.sigma, sol_r.sigma, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(sol_h.elongation, sol_r.elongation, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(grad_h, grad_r, rtol=1e-12, atol=1e-12)

    p = sol_h.X1s**2 + sol_h.X1c**2 + sol_h.Y1s**2 + sol_h.Y1c**2
    q = sol_h.X1s * sol_h.Y1c - sol_h.X1c * sol_h.Y1s
    classic_elong = (p + jnp.sqrt(p**2 - 4 * q**2)) / (2 * jnp.abs(q))
    np.testing.assert_allclose(sol_h.elongation, classic_elong, rtol=1e-13, atol=1e-13)


def test_exact_circular_cross_section_and_exact_qs_ad_guards():
    """Reverse-mode gradients stay finite at circular cross-sections and B20_anomaly==0."""

    # 1. Exact circular cross-section (p^2 == 4 q^2) gave NaN grad on main.
    circ_r1 = nax.Qsc(**CIRCULAR_AXIS, etabar=1.0, I2=0.1, order="r1")

    def circular_elongation(etabar):
        inputs = replace(circ_r1.inputs, etabar=etabar)
        sol = first_order_solution(
            inputs, circ_r1.geometry, circ_r1.sigma, circ_r1.iota, circ_r1.root_report
        )
        return sol.mean_elongation

    val_elong, grad_elong = jax.value_and_grad(circular_elongation)(jnp.asarray(1.0))
    np.testing.assert_allclose(val_elong, 1.0, atol=1e-15)
    assert np.isfinite(grad_elong)
    np.testing.assert_allclose(grad_elong, 0.0, atol=1e-15)

    # 2. Exact QS (B20_anomaly == 0) gave NaN grads in B20_residual and b20_diagnostics on main.
    base = nax.Qsc(**CIRCULAR_AXIS, etabar=0.8, I2=0.1, order="r2")

    def exact_qs_metrics(scale):
        b20 = jnp.full_like(base.B20, 1.0) + scale * jnp.cos(base.varphi)
        weights = base.geometry.d_l_d_phi
        mean = jnp.sum(b20 * weights) / jnp.sum(weights)
        anomaly = b20 - mean
        s2 = replace(
            base,
            second_order=replace(
                base.second_order,
                B20=b20,
                B20_mean=mean,
                B20_anomaly=anomaly,
                B20_residual=_safe_sqrt(jnp.sum(anomaly**2 * weights) / jnp.sum(weights))
                / base.inputs.B0,
            ),
        )
        diag = nax.b20_diagnostics(s2)
        return jnp.stack(
            (
                s2.B20_residual,
                diag.weighted_l2,
                diag.smooth_maximum,
                diag.grid_maximum,
                diag.nonzero_fourier_norm,
                diag.nonzero_fourier_l1,
                diag.fourier_tail_ratio,
            )
        )

    zero_scale = jnp.asarray(0.0)
    vals = exact_qs_metrics(zero_scale)
    np.testing.assert_allclose(vals, 0.0, atol=1e-15)
    grads = jax.jacrev(exact_qs_metrics)(zero_scale)
    assert np.all(np.isfinite(grads)), f"non-finite exact-QS grads: {grads}"

    # Verify smooth_maximum matches unscaled formula on nonzero anomaly (primal and grad).
    qa = nax.Qsc(**QA_PARAMS, order="r2")
    p = 16

    def unscaled_smooth_max(b20):
        w = qa.geometry.d_l_d_phi
        norm = (b20 - jnp.sum(w * b20) / jnp.sum(w)) / qa.inputs.B0
        return (jnp.sum(w * jnp.abs(norm) ** p) / jnp.sum(w)) ** (1 / p)

    def guarded_smooth_max(b20):
        s = replace(qa, second_order=replace(qa.second_order, B20=b20))
        return nax.b20_diagnostics(s, smooth_maximum_power=p).smooth_maximum

    np.testing.assert_allclose(guarded_smooth_max(qa.B20), unscaled_smooth_max(qa.B20), rtol=1e-14)
    np.testing.assert_allclose(
        jax.grad(guarded_smooth_max)(qa.B20), jax.grad(unscaled_smooth_max)(qa.B20), rtol=1e-13
    )

    # 3. iotaN == 0 with p2 == 0 must stay honest NaN (0/0), never silently overridden to 0.
    zero_iota = nax.Qsc(**CIRCULAR_AXIS, etabar=0.8, I2=0.0, p2=0.0, order="r2")
    assert np.isnan(zero_iota.beta_1s)
    assert np.isnan(zero_iota.DGeod_times_r2)


def test_ad_safe_helpers_preserve_nan_and_negative_inputs():
    """AD-safe zero guards must mask only exact zero and never swallow NaN, inf, or negatives."""

    # 1. End-to-end failed/NaN Qsc solves must report NaN B20_residual (never 0.0).
    for overrides in (dict(B2c=float("nan")), dict(p2=float("nan")), dict(etabar=0.0)):
        params = dict(rc=(1.0, 0.09), zs=(0.0, -0.09), nfp=2, etabar=0.95, nphi=15) | overrides
        bad_sol = nax.Qsc(**params, order="r2")
        assert np.isnan(bad_sol.B20_residual)

    # 2. _safe_sqrt preserves NaN and negative inputs in both primal and gradient.
    for bad in (jnp.asarray(jnp.nan), jnp.asarray(-1.0)):
        val, grad = jax.value_and_grad(_safe_sqrt)(bad)
        assert np.isnan(val)
        assert np.isnan(grad)
    val_zero, grad_zero = jax.value_and_grad(_safe_sqrt)(jnp.asarray(0.0))
    assert float(val_zero) == 0.0 and float(grad_zero) == 0.0

    # 3. _safe_complex_abs preserves NaN in real, imaginary, or both components.
    for re, im in ((jnp.nan, 0.0), (0.0, jnp.nan), (jnp.nan, jnp.nan)):
        z = jnp.asarray(re) + 1j * jnp.asarray(im)
        assert np.isnan(_safe_complex_abs(z))
        g_re, g_im = jax.grad(lambda a, b: _safe_complex_abs(a + 1j * b), argnums=(0, 1))(
            jnp.asarray(re), jnp.asarray(im)
        )
        assert np.isnan(g_re) and np.isnan(g_im)

    # 4. B20_residual, smooth_maximum, and fourier_tail_ratio propagate NaN (and inf -> NaN).
    base = nax.Qsc(**QA_PARAMS, order="r2")
    weights = base.geometry.d_l_d_phi

    def b20_residual_fn(b20):
        mean = jnp.sum(b20 * weights) / jnp.sum(weights)
        anomaly = b20 - mean
        return _safe_sqrt(jnp.sum(anomaly**2 * weights) / jnp.sum(weights)) / base.inputs.B0

    def diag_metrics(b20, B0):
        s = replace(
            base,
            inputs=replace(base.inputs, B0=B0),
            second_order=replace(base.second_order, B20=b20),
        )
        d = nax.b20_diagnostics(s)
        return (
            d.weighted_l2,
            d.smooth_maximum,
            d.nonzero_fourier_norm,
            d.nonzero_fourier_l1,
            d.fourier_tail_ratio,
        )

    b20_nan = base.B20.at[0].set(jnp.nan)
    res_val, res_grad = jax.value_and_grad(b20_residual_fn)(b20_nan)
    assert np.isnan(res_val)
    assert np.all(np.isnan(res_grad))

    nan_metrics = diag_metrics(b20_nan, base.inputs.B0)
    assert all(np.isnan(m) for m in nan_metrics)
    sm_grad = jax.grad(lambda b: diag_metrics(b, base.inputs.B0)[1])(b20_nan)
    tr_grad = jax.grad(lambda b: diag_metrics(b, base.inputs.B0)[4])(b20_nan)
    assert np.all(np.isnan(sm_grad))
    assert np.all(np.isnan(tr_grad))

    # Non-finite B20 (inf) and non-finite normalized anomaly (B0 == 0) must yield NaN, not 0.0.
    b20_inf = base.B20.at[0].set(jnp.inf)
    inf_metrics = diag_metrics(b20_inf, base.inputs.B0)
    assert np.isnan(inf_metrics[1]) and np.isnan(inf_metrics[4])
    zero_b0_metrics = diag_metrics(base.B20, jnp.asarray(0.0))
    assert np.isnan(zero_b0_metrics[1]) and np.isnan(zero_b0_metrics[4])

    # 5. total_field_jet and singularity_diagnostics propagate/reject NaN (never silently 0.0).
    nan_sol = replace(
        base, second_order=replace(base.second_order, B20=b20_nan, X20=base.X20.at[0].set(jnp.nan))
    )
    jet = nax.total_field_jet(nan_sol)
    assert np.isnan(jet.grad_grad_B_inverse_scale_length_vs_varphi[0])
    sing = nax.singularity_diagnostics(nan_sol)
    assert np.isinf(sing.r_singularity_vs_varphi[0])
    assert np.isinf(sing.residual_norm_vs_varphi[0])

    # 6. First-order hypot elongation propagates NaN in primal and gradient.
    r1 = nax.Qsc(**CIRCULAR_AXIS, etabar=1.0, I2=0.1, order="r1")

    def elong_from_sigma(sigma):
        sol = first_order_solution(r1.inputs, r1.geometry, sigma, r1.iota, r1.root_report)
        return sol.mean_elongation, sol.elongation

    sigma_nan = r1.sigma.at[0].set(jnp.nan)
    (mean_e, e_arr), grad_e = jax.value_and_grad(elong_from_sigma, has_aux=True)(sigma_nan)
    assert np.isnan(mean_e)
    assert np.isnan(e_arr[0])
    assert np.isnan(grad_e[0])


def test_reverse_mode_when_the_second_order_solve_is_unused():
    """The gradient of iota ignores the second-order solution that Qsc also returns."""

    def iota(etabar):
        return nax.Qsc(
            rc=[1, 0.155, 0.0102], zs=[0, 0.154, 0.0111], nfp=2, etabar=etabar, order="r2", nphi=31
        ).iota

    np.testing.assert_allclose(jax.grad(iota)(0.64), jax.jacfwd(iota)(0.64), rtol=1e-10)


def test_optimize_B2c_nphi_241_half_period_converges_with_matching_gradients():
    """High-resolution half-period-shifted QS case stays converged with AD/FD parity."""

    rc = np.array([1.0, 0.144685, -0.005539, -0.006364])
    zs = np.array([0.0, 0.106157, -0.063664, -0.004317])
    signs = (-1) ** np.arange(len(rc))
    rc_hp, zs_hp = rc * signs, zs * signs

    sol = nax.Qsc(rc=rc_hp, zs=zs_hp, nfp=2, etabar=-2.044, nphi=241, order="r2")
    opt = nax.optimize_B2c(sol)
    report = opt.solution.linear_report
    assert bool(report.converged)
    assert bool(report.well_conditioned)

    direct = solve_second_order(
        replace(
            sol,
            inputs=replace(sol.inputs, B2c=opt.B2c_optimal),
            second_order=None,
            mercier=None,
            field_jet=None,
            singularity=None,
            third_order=None,
        )
    )
    np.testing.assert_allclose(opt.solution.X20, direct.X20, rtol=1e-11, atol=1e-10)

    def objective(etabar):
        s = nax.Qsc(rc=rc_hp, zs=zs_hp, nfp=2, etabar=etabar, nphi=241, order="r2")
        return jnp.sum(nax.optimize_B2c(s).solution.X20)

    eta0 = -2.044
    step = 1e-6
    rev = float(jax.grad(objective)(eta0))
    fwd = float(jax.jvp(objective, (eta0,), (1.0,))[1])
    fd = (float(objective(eta0 + step)) - float(objective(eta0 - step))) / (2 * step)
    assert np.isfinite(rev) and np.isfinite(fwd)
    np.testing.assert_allclose(rev, fwd, rtol=1e-8)
    np.testing.assert_allclose(rev, fd, rtol=1e-4)
