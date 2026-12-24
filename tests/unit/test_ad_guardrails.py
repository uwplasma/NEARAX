"""AD and numerical guardrails for geometry, plasma gradients, and dense solvers."""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import pyqsc_jax as qsc
import pyqsc_jax.plasma as qp
from pyqsc_jax.geometry import _qi_axis, compute_axis_geometry
from pyqsc_jax.solvers import (
    RootSolveOptions,
    _gate_tangent,
    dense_newton_root,
    implicit_dense_linear_solve,
    implicit_dense_root,
)
from pyqsc_jax.spectral import differentiation_matrix


def _central_difference(function, value, step=1e-5):
    return (function(value + step) - function(value - step)) / (2 * step)


# --- Geometry: inflection-point double-where AD ------------------------------------------


def test_geometry_inflection_point_preserves_primal_and_finite_ad():
    """Inflection points stay NaN in primal Frenet vectors without poisoning grad or jvp."""

    def build_geometry(z2):
        axis = _qi_axis(
            rc=[1.0, 0.0, 0.0], zs=jnp.array([0.0, 0.0, z2]), nfp=1, even_mode=2, odd_mode=1
        )
        return compute_axis_geometry(axis, nphi=9)

    z2 = 0.35
    geom = build_geometry(z2)
    assert float(geom.curvature[0]) == 0.0
    assert not bool(geom.diagnostics.frenet_valid)
    assert np.all(np.isnan(geom.normal_cylindrical[0]))
    assert np.all(np.isnan(geom.binormal_cylindrical[0]))
    assert np.isnan(geom.torsion[0])

    # Degenerate zero-radius axis keeps NaN curvature (primal parity with linalg.norm).
    degenerate = compute_axis_geometry(qsc.Axis(rc=[0.0], zs=[0.0]), nphi=5)
    assert np.all(np.isnan(degenerate.curvature))

    def combined_observable(z):
        g = build_geometry(z)
        masked_torsion = jnp.sum(jnp.where(g.curvature > 1e-10, g.torsion, 0.0))
        return (
            0.7 * g.curvature[0]
            + 1.3 * g.curvature[2]
            - 0.9 * g.normal_cylindrical[2, 0]
            + 0.5 * g.binormal_cylindrical[2, 2]
            + 0.4 * g.torsion[2]
            + 0.2 * masked_torsion
        )

    expected = _central_difference(jax.jit(combined_observable), z2)
    rev = jax.jit(jax.grad(combined_observable))(z2)
    _, fwd = jax.jit(lambda z: jax.jvp(combined_observable, (z,), (1.0,)))(z2)
    assert np.isfinite(rev) and np.isfinite(fwd)
    np.testing.assert_allclose(rev, expected, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(fwd, expected, rtol=1e-7, atol=1e-9)


# --- Plasma: zero-current AD leak and lasym guard ----------------------------------------


@pytest.fixture(scope="module")
def finite_current_solution():
    return qsc.Qsc(
        rc=(1.0, 0.09),
        zs=(0.0, -0.09),
        nfp=1,
        etabar=0.95,
        B2c=-0.7,
        I2=0.9,
        p2=-600000.0,
        order="r2",
        nphi=7,
    )


def test_plasma_gradient_finite_current_does_not_leak_zero_current_nan(finite_current_solution):
    """I2 != 0 stays finite under grad, jvp, and vmapped grad even when iotaN == 0."""

    base = finite_current_solution

    def exact_channel(scale):
        chi = base.inputs.sG * base.inputs.spsi
        return qp.elliptical_channel_gradient(
            base.X1c * scale, base.sigma, parallel_current_mu0=2 * chi * base.inputs.I2, chi=chi
        )[2, 1, 2]

    expected = jax.grad(exact_channel)(1.0)

    def scaled_gradient(scale):
        solution = replace(base, iotaN=jnp.asarray(0.0), X1c=base.X1c * scale)
        return qsc.plasma_gradient_on_axis(
            solution, formal_radius=0.05, angular_resolution=8
        ).gradient_frenet[2, 1, 2]

    grad_value = jax.jit(jax.grad(scaled_gradient))(1.0)
    _, jvp_value = jax.jit(lambda s: jax.jvp(scaled_gradient, (s,), (1.0,)))(1.0)
    assert np.isfinite(grad_value) and np.isfinite(jvp_value)
    np.testing.assert_allclose(grad_value, expected, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(jvp_value, expected, rtol=1e-12, atol=1e-14)

    # Verify vmap(grad) where lax.cond lowers to select across I2 == 0 and I2 != 0.
    def batched_component(scale, current, iota_n):
        inputs = replace(base.inputs, I2=current)
        solution = replace(base, inputs=inputs, iotaN=iota_n, X1c=base.X1c * scale)
        return qsc.plasma_gradient_on_axis(
            solution, formal_radius=0.05, angular_resolution=8
        ).gradient_frenet[2, 1, 2]

    currents = jnp.array([0.0, 0.9])
    iotas = jnp.array([base.iotaN, 0.0])
    grads = jax.jit(jax.vmap(jax.grad(batched_component), in_axes=(None, 0, 0)))(
        1.0, currents, iotas
    )
    assert np.all(np.isfinite(grads))
    np.testing.assert_allclose(grads[1], expected, rtol=1e-12, atol=1e-14)


def test_plasma_gradient_lasym_guard_at_zero_current_and_parity_at_finite_current(
    finite_current_solution,
):
    """I2 == 0 rejects asymmetric solutions; I2 != 0 stays valid and differentiable."""

    base = finite_current_solution
    asymmetric_axis = replace(base.inputs.axis, rs=jnp.array([0.0, 0.01]))
    asymmetric_zero = replace(
        base, inputs=replace(base.inputs, axis=asymmetric_axis, I2=jnp.asarray(0.0))
    )
    assert bool(asymmetric_zero.lasym)
    with pytest.raises(ValueError, match="stellarator-symmetric"):
        qsc.plasma_gradient_on_axis(asymmetric_zero, formal_radius=0.05, angular_resolution=8)
    with pytest.raises(ValueError, match="stellarator-symmetric"):
        qp.zero_current_gradient(asymmetric_zero, jnp.zeros((7, 3)), formal_radius=0.05)

    # Under jit, invalid asymmetric zero-current returns NaN instead of a wrong number.
    traced_zero = jax.jit(
        lambda sol: (
            qsc.plasma_gradient_on_axis(
                sol, formal_radius=0.05, angular_resolution=8
            ).gradient_frenet
        )
    )(asymmetric_zero)
    assert np.all(np.isnan(traced_zero))

    # Asymmetric finite-current solution remains valid and differentiable.
    asymmetric_current = replace(base, inputs=replace(base.inputs, axis=asymmetric_axis))
    assert bool(asymmetric_current.lasym)
    chi = base.inputs.sG * base.inputs.spsi
    expected_asym = jax.grad(
        lambda s: qp.elliptical_channel_gradient(
            asymmetric_current.X1c * s,
            asymmetric_current.sigma,
            parallel_current_mu0=2 * chi * base.inputs.I2,
            chi=chi,
        )[2, 1, 2]
    )(1.0)
    grad_asym = jax.jit(
        jax.grad(
            lambda s: qsc.plasma_gradient_on_axis(
                replace(asymmetric_current, X1c=asymmetric_current.X1c * s),
                formal_radius=0.05,
                angular_resolution=8,
            ).gradient_frenet[2, 1, 2]
        )
    )(1.0)
    assert np.isfinite(grad_asym)
    np.testing.assert_allclose(grad_asym, expected_asym, rtol=1e-12, atol=1e-14)

    # Symmetric zero-current solution keeps finite primal and exact a^2 scaling derivative.
    symmetric_zero = replace(base, inputs=replace(base.inputs, I2=jnp.asarray(0.0)))
    assert not bool(symmetric_zero.lasym)
    val_sym, grad_sym = jax.jit(
        jax.value_and_grad(
            lambda radius: qsc.plasma_gradient_on_axis(
                symmetric_zero, formal_radius=radius, angular_resolution=8
            ).gradient_frenet[2, 1, 1]
        )
    )(0.05)
    assert np.isfinite(val_sym) and np.isfinite(grad_sym)
    # Zero-current gradient scales as radius**2, so dG/dr = 2 G / r.
    np.testing.assert_allclose(grad_sym, 2.0 * val_sym / 0.05, rtol=1e-12, atol=1e-14)


# --- Solvers: grid-scaled residual floor and zero-safe _gate_tangent ----------------------


def test_newton_residual_floor_scales_with_grid_size():
    """Converged spectral solves pass at zero tolerances with finite implicit grads."""

    nphi = 61
    derivative = differentiation_matrix(nphi, period=2 * jnp.pi)
    phi = jnp.linspace(0.0, 2 * jnp.pi, nphi, endpoint=False)
    target = jnp.sin(phi) + 0.25 * jnp.cos(2 * phi)

    def solve(scale, max_steps):
        rhs = derivative @ (scale * target) + (scale * target) + 0.1 * (scale * target) ** 3
        options = RootSolveOptions(atol=0.0, rtol=0.0, max_steps=max_steps)
        return implicit_dense_root(
            lambda u: derivative @ u + u + 0.1 * u**3 - rhs, jnp.zeros(nphi), options=options
        )

    root, converged = jax.jit(lambda s: solve(s, 20))(1.0)
    _, unfinished = jax.jit(lambda s: solve(s, 2))(1.0)
    assert bool(converged.converged) and not bool(converged.line_search_failed)
    assert 0.0 < float(converged.tolerance) < 1e-13 * nphi
    assert not bool(unfinished.converged)
    assert float(unfinished.residual_norm) > 1e3 * float(unfinished.tolerance)
    np.testing.assert_allclose(root, target, atol=1e-13)

    # Implicit gradient of sum(root) w.r.t. scale is sum(target).
    grad_scale = jax.jit(jax.grad(lambda s: jnp.sum(solve(s, 20)[0])))(1.0)
    assert np.isfinite(grad_scale)
    np.testing.assert_allclose(grad_scale, jnp.sum(target), atol=1e-10)

    # Non-finite Jacobian never inflates tolerance to inf.
    _, singular_report = dense_newton_root(
        lambda x: jnp.sqrt(x) - 1.0, jnp.asarray(0.0), options=RootSolveOptions(max_steps=0)
    )
    assert not bool(singular_report.converged)
    assert np.isfinite(singular_report.tolerance)


def test_newton_per_row_floor_rejects_poorly_scaled_unconverged_rows():
    """A huge row scale must never mask an unconverged small row or enable its implicit grad."""

    def scaled_solve(target, max_steps, step_tolerance=1e-13):
        return implicit_dense_root(
            lambda x: jnp.array([1e8 * (x[0] - 1e8), x[1] ** 2 - target]),
            jnp.array([1e8, 1.0]),
            options=RootSolveOptions(max_steps=max_steps, step_tolerance=step_tolerance),
        )

    for max_steps in (0, 1):
        root, report = scaled_solve(2.0, max_steps)
        assert not bool(report.converged)
        assert float(report.residual_norm) > float(report.tolerance)
        assert float(report.tolerance) <= 1e-12
        assert np.isfinite(root).all()
        assert np.isnan(jax.grad(lambda p, steps=max_steps: scaled_solve(p, steps)[0][1])(2.0))

    root, report = scaled_solve(2.0, 20, step_tolerance=0.0)
    assert bool(report.converged)
    np.testing.assert_allclose(root[1], jnp.sqrt(2.0), rtol=1e-13)
    np.testing.assert_allclose(
        jax.grad(lambda p: scaled_solve(p, 20, step_tolerance=0.0)[0][1])(2.0),
        1.0 / (2.0 * jnp.sqrt(2.0)),
        rtol=1e-12,
    )


def test_gate_tangent_preserves_finite_gradients_on_masked_fallbacks_and_independent_params():
    """_gate_tangent poisons nonzero invalid derivatives without turning 0 * NaN into NaN."""

    # 1. Masked fallback after an unconverged root solve keeps the fallback gradient finite.
    def root_with_fallback(parameter):
        root, report = implicit_dense_root(
            lambda x: x**2 - parameter, jnp.asarray(1.0), options=RootSolveOptions(max_steps=1)
        )
        return jnp.where(report.converged, root, 2.5 * parameter)

    np.testing.assert_allclose(jax.jit(jax.grad(root_with_fallback))(2.0), 2.5)
    np.testing.assert_allclose(jax.jvp(root_with_fallback, (2.0,), (1.0,))[1], 2.5)

    # 2. Masked fallback after an unconverged linear solve keeps the fallback gradient finite.
    def _ill_matrix(parameter):
        return jnp.asarray(
            [[parameter, 1.0 / 3, 1.0 / 7], [1.0 / 3, 1.0 / 5, 1.0 / 11], [1.0 / 7, 1.0 / 11, 0.13]]
        )

    def linear_with_fallback(parameter):
        sol, report = implicit_dense_linear_solve(
            _ill_matrix(parameter), jnp.asarray([1.0, 2.0, 3.0]), residual_tolerance=0.0
        )
        return jnp.where(report.converged, jnp.sum(sol), 3.0 * parameter)

    _, lin_report = implicit_dense_linear_solve(
        _ill_matrix(1.1), jnp.asarray([1.0, 2.0, 3.0]), residual_tolerance=0.0
    )
    assert not bool(lin_report.converged) and bool(lin_report.finite)
    np.testing.assert_allclose(jax.jit(jax.grad(linear_with_fallback))(1.1), 3.0)

    # 3. Forward-mode derivative w.r.t. an independent parameter stays finite on failed solve.
    def independent_jvp(p, q):
        root, _ = implicit_dense_root(
            lambda x: x**2 - p, jnp.asarray(1.0), options=RootSolveOptions(max_steps=1)
        )
        return root + q**2

    np.testing.assert_allclose(jax.jvp(independent_jvp, (2.0, 3.0), (0.0, 1.0))[1], 6.0)
    np.testing.assert_allclose(jax.grad(independent_jvp, argnums=1)(2.0, 3.0), 6.0)

    # 4. Batched vmap with mixed valid/invalid solves masked by validity stays finite
    #    under jit(grad), jit(jacrev), and jacfwd.
    def batched_masked_vec(scales):
        xs = jnp.stack(
            (jnp.array([scales[0], 2 * scales[0]]), jnp.array([3 * scales[1], 4 * scales[1]]))
        )
        valids = jnp.array([True, False])
        gated = jax.vmap(_gate_tangent)(xs**2, valids)
        return jnp.where(
            valids[:, None], gated, jnp.array([[0.0, 0.0], [scales[1], 2 * scales[1]]])
        )

    scales0 = jnp.array([2.0, 3.0])
    expected_jac = np.array([[[4.0, 0.0], [16.0, 0.0]], [[0.0, 1.0], [0.0, 2.0]]])
    np.testing.assert_allclose(
        jax.jit(jax.grad(lambda s: jnp.sum(batched_masked_vec(jnp.array([s, s])))))(2.0), 23.0
    )
    np.testing.assert_allclose(jax.jit(jax.jacrev(batched_masked_vec))(scales0), expected_jac)
    np.testing.assert_allclose(jax.jacfwd(batched_masked_vec)(scales0), expected_jac)

    # 5. Unmasked failed solves still poison derivatives with NaN; valid solves stay exact.
    def unconverged(parameter):
        return implicit_dense_root(
            lambda x: x**2 - parameter, jnp.asarray(1.0), options=RootSolveOptions(max_steps=1)
        )[0]

    assert np.isnan(jax.grad(unconverged)(2.0))
    assert np.isnan(jax.jvp(unconverged, (2.0,), (1.0,))[1])

    def converged_root(parameter):
        return implicit_dense_root(lambda x: x**2 - parameter, jnp.asarray(1.0))[0]

    np.testing.assert_allclose(jax.grad(converged_root)(2.0), 1 / (2 * jnp.sqrt(2.0)), rtol=1e-12)
    np.testing.assert_allclose(
        jax.grad(jax.grad(converged_root))(2.0), -1 / (4 * 2.0**1.5), rtol=1e-11
    )
