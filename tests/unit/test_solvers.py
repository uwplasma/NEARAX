"""Dense Newton and implicit linear solves: convergence, failure semantics, derivatives."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import nearax as nax
from nearax.solvers import (
    RootSolveOptions,
    _largest,
    _linear_columns_converged,
    dense_newton_root,
    implicit_dense_linear_solve,
    implicit_dense_root,
)


def test_newton_converges_with_backtracking_and_reports_it():
    """Newton finds sqrt(2) cleanly and needs backtracking for x**3 = 1 from x = 0.1."""

    root, report = dense_newton_root(lambda x: x**2 - 2.0, jnp.asarray(1.0))
    np.testing.assert_allclose(root, jnp.sqrt(2.0), rtol=2e-13)
    assert bool(report.converged) and bool(report.finite) and not bool(report.stagnated)
    assert 0 < int(report.iterations) < 20
    assert report.residual_norm <= report.tolerance
    np.testing.assert_allclose(report.jacobian_condition_estimate, 1.0)
    assert report.jacobian_condition_number is None

    root, report = dense_newton_root(lambda x: x**3 - 1.0, jnp.asarray(0.1))
    np.testing.assert_allclose(root, 1.0, rtol=2e-12)
    assert bool(report.converged) and not bool(report.line_search_failed)
    assert int(report.backtracking_steps) > 0


def test_newton_failures_are_reported_not_hidden():
    """An iteration cap and a rootless residual both return a finite, unconverged report."""

    root, report = dense_newton_root(
        lambda x: x**2 - 2.0, jnp.asarray(1.0), options=RootSolveOptions(max_steps=0)
    )
    np.testing.assert_allclose(root, 1.0)
    assert not bool(report.converged) and bool(report.finite)
    assert int(report.iterations) == 0

    # x**2 + 1 has no real root: the first step lands on the minimum x = 0 where J = 0.
    root, report = dense_newton_root(lambda x: x**2 + 1.0, jnp.asarray(1.0))
    np.testing.assert_allclose(root, 0.0, atol=1e-15)
    np.testing.assert_allclose(report.residual_norm, 1.0)
    assert bool(report.line_search_failed)
    assert not bool(report.converged) and not bool(report.stagnated)


def test_implicit_root_derivative_uses_the_converged_equation():
    """d sqrt(p)/dp = 1/(2 sqrt(p)) through the implicit-function theorem, under jit."""

    def root(parameter):
        return implicit_dense_root(lambda x: x**2 - parameter, jnp.asarray(1.0))[0]

    np.testing.assert_allclose(jax.jit(root)(2.0), jnp.sqrt(2.0), rtol=2e-13)
    np.testing.assert_allclose(jax.grad(root)(2.0), 1 / (2 * jnp.sqrt(2.0)), rtol=2e-12)


@pytest.mark.parametrize("solve", [dense_newton_root, implicit_dense_root])
def test_integer_guess_is_converted_to_float(solve):
    """An integer guess gives the float result; a float32 guess keeps its dtype."""

    root, report = solve(lambda x: x**2 - 2, [1])
    assert report.converged and root.dtype == jnp.float64
    np.testing.assert_allclose(root, [np.sqrt(2)], rtol=1e-13)
    single = solve(lambda x: x**2 - 2, jnp.ones(1, jnp.float32))[0]
    assert single.dtype == jnp.float32


def test_failed_root_solve_poisons_implicit_derivative():
    """An unconverged solve keeps its primal value but returns NaN grad and JVP."""

    def unconverged(parameter):
        return implicit_dense_root(
            lambda x: x**2 - parameter, jnp.asarray(1.0), options=RootSolveOptions(max_steps=1)
        )[0]

    assert np.isnan(jax.grad(unconverged)(2.0))
    assert np.isnan(jax.jit(jax.grad(unconverged))(2.0))
    assert np.isnan(jax.jvp(unconverged, (2.0,), (1.0,))[1])
    assert np.isfinite(unconverged(2.0))


def test_forward_over_forward_with_a_masked_failed_solve():
    """At a singular Jacobian only this order keeps the fallback's second derivative."""

    def masked(parameter):
        root, report = implicit_dense_root(lambda x: x**2 + 0 * parameter + 1.0, jnp.asarray(0.0))
        return jnp.where(report.converged, root, parameter**3)

    np.testing.assert_allclose(jax.jacfwd(jax.jacfwd(masked))(2.0), 12.0, rtol=1e-14)


def test_implicit_linear_solve_value_and_derivatives():
    """Linear solve matches numpy; jacfwd == jacrev == central difference."""

    base = jnp.asarray([[3.0, 0.4, -0.2], [0.1, 2.5, 0.3], [-0.5, 0.2, 1.8]])
    right_hand_side = jnp.asarray([1.0, -2.0, 0.5])
    solution, report = implicit_dense_linear_solve(base, right_hand_side)
    np.testing.assert_allclose(solution, jnp.linalg.solve(base, right_hand_side))
    assert bool(report.converged) and bool(report.finite) and bool(report.well_conditioned)
    assert report.relative_residual_norm < 1e-14

    def solve_for(parameter):
        matrix = base + parameter * jnp.eye(3)
        return implicit_dense_linear_solve(matrix, right_hand_side * (1 + parameter))[0]

    forward = jax.jacfwd(solve_for)(0.3)
    reverse = jax.jacrev(solve_for)(0.3)
    step = 1e-6
    finite_difference = (solve_for(0.3 + step) - solve_for(0.3 - step)) / (2 * step)
    np.testing.assert_allclose(forward, reverse, rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(forward, finite_difference, rtol=1e-8)


def test_implicit_linear_solve_multi_rhs_primal_grad_and_bad_column():
    """2-D (n, k) RHS matches numpy in primal/AD, and one bad column poisons convergence."""

    base = jnp.asarray([[3.0, 0.4, -0.2], [0.1, 2.5, 0.3], [-0.5, 0.2, 1.8]])
    rhs_pair = jnp.asarray([[1.0, -0.5], [-2.0, 1.2], [0.5, 0.3]])
    solution, report = implicit_dense_linear_solve(base, rhs_pair)
    np.testing.assert_allclose(solution, jnp.linalg.solve(base, rhs_pair))
    assert bool(report.converged) and bool(report.finite) and bool(report.well_conditioned)
    assert report.relative_residual_norm < 1e-14
    assert report.residual_norm.shape == ()
    assert report.relative_residual_norm.shape == ()

    def solve_for(parameter):
        matrix = base + parameter * jnp.eye(3)
        scaled_rhs = rhs_pair * jnp.asarray([1.0 + parameter, 1.0 - 0.5 * parameter])
        return implicit_dense_linear_solve(matrix, scaled_rhs)[0]

    forward = jax.jacfwd(solve_for)(0.3)
    reverse = jax.jacrev(solve_for)(0.3)
    step = 1e-6
    finite_difference = (solve_for(0.3 + step) - solve_for(0.3 - step)) / (2 * step)
    np.testing.assert_allclose(forward, reverse, rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(forward, finite_difference, rtol=1e-8)

    # A tiny unconverged column must fail per-column convergence despite a huge good column.
    def pair_solve(scale):
        matrix = jnp.asarray([[1.0, 1.0], [1.0, 1.0 + 1e-12 * scale]])
        good_col = jnp.asarray([1e8, 1e8])
        bad_col = jnp.asarray([1e-6, 0.0])
        return implicit_dense_linear_solve(
            matrix, jnp.stack((good_col, bad_col), axis=-1), residual_tolerance=1e-8
        )

    _, good_only_report = implicit_dense_linear_solve(
        jnp.asarray([[1.0, 1.0], [1.0, 1.0 + 1e-12]]),
        jnp.asarray([1e8, 1e8]),
        residual_tolerance=1e-8,
    )
    assert bool(good_only_report.converged)

    _, pair_report = pair_solve(1.0)
    assert not bool(pair_report.converged)
    assert float(pair_report.relative_residual_norm) > 1e-8
    assert np.isnan(jax.grad(lambda s: jnp.sum(pair_solve(s)[0][:, 0]))(1.0))


def test_singular_linear_solve_poisons_derivative():
    """The derivative through an exactly singular matrix is NaN, not a silent number."""

    def objective(parameter):
        matrix = jnp.asarray([[parameter, 1.0], [1.0, 1.0]])
        return jnp.sum(implicit_dense_linear_solve(matrix, jnp.asarray([1.0, 2.0]))[0])

    assert np.isfinite(jax.grad(objective)(2.0))
    assert np.isnan(jax.grad(objective)(1.0))


def test_condition_estimate_brackets_the_exact_condition_number():
    """The 1-norm estimate lies within a factor 10 below the exact value for kappa ~ 1e8."""

    rng = np.random.default_rng(0)
    q1, _ = np.linalg.qr(rng.normal(size=(40, 40)))
    q2, _ = np.linalg.qr(rng.normal(size=(40, 40)))
    matrix = jnp.asarray(q1 @ np.diag(np.logspace(0, -8, 40)) @ q2)
    right_hand_side = jnp.ones(40)

    _, report = implicit_dense_linear_solve(matrix, right_hand_side, exact_condition_number=True)
    # The estimate is a lower bound in exact arithmetic. At kappa ~ 1e8,
    # independent LU solves can differ by more than 1e-10 in float64.
    a = np.asarray(matrix)
    inverse = np.linalg.inv(a)
    reference = np.linalg.norm(a, 1) * np.linalg.norm(inverse, 1)
    # X = A^-1 (I - R) for R = I - A X. Account for both inverse residuals.
    identity = np.eye(len(a))
    ref_error = np.linalg.norm(identity - a @ inverse, 1)
    lu_error = np.linalg.norm(identity - a @ np.asarray(jnp.linalg.inv(matrix)), 1)
    assert max(ref_error, lu_error) < 1e-6
    upper = reference * (1 + lu_error) / (1 - ref_error)
    assert reference / 10 <= report.condition_estimate <= upper
    diagonal = jnp.diag(jnp.asarray([1.0, 2.0**-27]))
    _, known = implicit_dense_linear_solve(diagonal, jnp.ones(2))
    assert known.condition_estimate == 2.0**27
    np.testing.assert_allclose(report.condition_number, np.linalg.cond(np.asarray(matrix)))
    _, cheap = implicit_dense_linear_solve(matrix, right_hand_side)
    assert cheap.condition_number is None

    options = RootSolveOptions(exact_condition_number=True, rtol=1e-10)
    _, root_report = dense_newton_root(
        lambda x: (matrix + jnp.diag(x**2)) @ x - right_hand_side, jnp.zeros(40), options=options
    )
    assert root_report.jacobian_condition_number is not None
    assert np.isfinite(root_report.jacobian_condition_estimate)


def test_solver_option_and_shape_guards():
    """Negative tolerances, non-square matrices and mismatched right-hand sides raise."""

    for kwargs in (
        {"atol": -1.0},
        {"rtol": -1.0},
        {"step_tolerance": -1.0},
        {"max_steps": -1},
        {"max_backtracking_steps": -1},
    ):
        with pytest.raises(ValueError):
            RootSolveOptions(**kwargs)
    for matrix, right_hand_side, message in (
        (jnp.ones(2), jnp.ones(2), "square"),
        (jnp.ones((2, 3)), jnp.ones(2), "square"),
        (jnp.eye(2), jnp.ones((2, 0)), "right_hand_side"),
        (jnp.eye(2), jnp.ones((3, 2)), "right_hand_side"),
        (jnp.eye(2), jnp.ones((2, 1, 1)), "right_hand_side"),
        (jnp.eye(2), jnp.ones(3), "right_hand_side"),
    ):
        with pytest.raises(ValueError, match=message):
            implicit_dense_linear_solve(matrix, right_hand_side)
    for kwargs, message in (
        ({"residual_tolerance": -1.0}, "residual_tolerance"),
        ({"condition_limit": 0.0}, "condition_limit"),
    ):
        with pytest.raises(ValueError, match=message):
            implicit_dense_linear_solve(jnp.eye(2), jnp.ones(2), **kwargs)


def test_roundoff_scaled_linear_convergence_and_bad_solve_rejection():
    """Roundoff floor accepts operator-scaled rounding error while rejecting bad solves."""

    # Well-conditioned system where ||A||_inf * ||x||_inf >> ||b||_inf: a tiny residual at
    # the matrix-vector roundoff level exceeds 1e-11 * ||b||_inf but is far below the floor.
    n = 200
    a_well = jnp.eye(n).at[0, 0].set(1.0e5).at[0, 1].set(-1.0e5)
    rhs = jnp.zeros(n).at[1].set(1.0)
    sol_exact = jnp.linalg.solve(a_well, rhs)
    # Construct a solution with operator-scale roundoff residual (2e-16 * ||A|| ||x|| = 4e-11)
    # that exceeds 1e-11 * ||b||_inf while staying below both the roundoff floor and 10*tol cap.
    r_roundoff = 2.0e-16 * jnp.max(jnp.sum(jnp.abs(a_well), axis=1)) * jnp.max(jnp.abs(sol_exact))
    rhs_norm = jnp.max(jnp.abs(rhs))
    assert float(r_roundoff / rhs_norm) > 1e-11
    assert bool(
        _linear_columns_converged(
            a_well,
            sol_exact,
            rhs,
            r_roundoff,
            rhs_norm,
            residual_tolerance=1e-11,
            well_conditioned=jnp.asarray(True),
        )
    )
    # A genuinely bad residual (above the roundoff floor) must still fail.
    r_bad = jnp.asarray(1.0e-6)
    assert not bool(
        _linear_columns_converged(
            a_well,
            sol_exact,
            rhs,
            r_bad,
            rhs_norm,
            residual_tolerance=1e-11,
            well_conditioned=jnp.asarray(True),
        )
    )
    # Multi-column RHS: one column at roundoff floor and one genuinely bad column must fail.
    assert not bool(
        _linear_columns_converged(
            a_well,
            jnp.stack([sol_exact, sol_exact], axis=-1),
            jnp.stack([rhs, rhs], axis=-1),
            jnp.asarray([r_roundoff, r_bad]),
            jnp.asarray([rhs_norm, rhs_norm]),
            residual_tolerance=1e-11,
            well_conditioned=jnp.asarray(True),
        )
    )
    # Float64 relative cap (10 * residual_tolerance): even when
    # n * eps * ||A|| ||x|| >> 10 * residual_tolerance * ||b||, a residual just below
    # the cap passes and a column just above the cap is rejected.
    a_huge = jnp.eye(n).at[0, 0].set(1.0e10).at[0, 1].set(-1.0e10)
    sol_huge = jnp.linalg.solve(a_huge, rhs)
    raw_huge = (
        max(4.0, float(n))
        * jnp.finfo(a_huge.dtype).eps
        * (jnp.max(jnp.sum(jnp.abs(a_huge), axis=1)) * jnp.max(jnp.abs(sol_huge)) + rhs_norm)
    )
    assert float(raw_huge / rhs_norm) > 1.0e-4  # uncapped formula would exceed 1e-4
    tol = 1e-11
    cap = 10.0 * tol
    assert bool(
        _linear_columns_converged(
            a_huge,
            sol_huge,
            rhs,
            jnp.asarray(0.99 * cap) * rhs_norm,
            rhs_norm,
            residual_tolerance=tol,
            well_conditioned=jnp.asarray(True),
        )
    )
    assert not bool(
        _linear_columns_converged(
            a_huge,
            sol_huge,
            rhs,
            jnp.asarray(1.01 * cap) * rhs_norm,
            rhs_norm,
            residual_tolerance=tol,
            well_conditioned=jnp.asarray(True),
        )
    )
    assert not bool(
        _linear_columns_converged(
            a_huge,
            jnp.stack([sol_huge, sol_huge], axis=-1),
            jnp.stack([rhs, rhs], axis=-1),
            jnp.asarray([0.99 * cap, 1.01 * cap]) * rhs_norm,
            jnp.asarray([rhs_norm, rhs_norm]),
            residual_tolerance=tol,
            well_conditioned=jnp.asarray(True),
        )
    )
    # Respects tighter user tolerance (e.g. 1e-13 caps extra allowance at 1e-12).
    assert not bool(
        _linear_columns_converged(
            a_huge,
            sol_huge,
            rhs,
            jnp.asarray(1.01e-12) * rhs_norm,
            rhs_norm,
            residual_tolerance=1e-13,
            well_conditioned=jnp.asarray(True),
        )
    )
    # Explicit float32 arrays under x64 must keep the base relative test and close the
    # tangent gate on large misses even when condition_estimate < condition_limit (1e12).
    a_f32 = jnp.asarray([[1.0, 1.0], [1.0, 1.0 + 2.0**-23]], dtype=jnp.float32)
    b_f32 = jnp.asarray([0.1, 0.0], dtype=jnp.float32)
    _, f32_report = implicit_dense_linear_solve(a_f32, b_f32)
    assert bool(f32_report.well_conditioned)
    assert float(f32_report.relative_residual_norm) > 0.1
    assert not bool(f32_report.converged)

    def f32_solve(scale):
        mat = jnp.asarray([[1.0, 1.0], [1.0, 1.0 + scale * jnp.float32(2.0**-23)]], jnp.float32)
        return implicit_dense_linear_solve(mat, b_f32)[0]

    assert np.isnan(jax.grad(lambda s: jnp.sum(f32_solve(s)))(jnp.float32(1.0)))
    assert np.all(np.isnan(jax.jvp(f32_solve, (jnp.float32(1.0),), (jnp.float32(1.0),))[1]))
    # Explicit zero tolerance must never invoke the roundoff floor.
    assert not bool(
        _linear_columns_converged(
            a_well,
            sol_exact,
            rhs,
            jnp.asarray(1.0e-16),
            rhs_norm,
            residual_tolerance=0.0,
            well_conditioned=jnp.asarray(True),
        )
    )
    # An ill-conditioned solve must not invoke the roundoff floor.
    assert not bool(
        _linear_columns_converged(
            a_well,
            sol_exact,
            rhs,
            r_roundoff,
            rhs_norm,
            residual_tolerance=1e-11,
            well_conditioned=jnp.asarray(False),
        )
    )

    # End-to-end: ill-conditioned linear solve with residual_tolerance=1e-8 still fails
    # convergence and poisons both forward-mode JVP and reverse-mode grad with NaN.
    def bad_solve(scale):
        matrix = jnp.asarray([[1.0, 1.0], [1.0, 1.0 + 1e-12 * scale]])
        return implicit_dense_linear_solve(
            matrix, jnp.asarray([1e-6, 0.0]), residual_tolerance=1e-8
        )[0]

    _, bad_report = implicit_dense_linear_solve(
        jnp.asarray([[1.0, 1.0], [1.0, 1.0 + 1e-12]]),
        jnp.asarray([1e-6, 0.0]),
        residual_tolerance=1e-8,
    )
    assert not bool(bad_report.converged)
    assert not bool(bad_report.well_conditioned)
    assert np.isnan(jax.grad(lambda s: jnp.sum(bad_solve(s)))(1.0))
    assert np.all(np.isnan(jax.jvp(bad_solve, (1.0,), (1.0,))[1]))


def test_import_nearax_loads_solvax_guards():
    """Importing nearax loads solvax so its CPU hang guards register before tracing."""
    import subprocess
    import sys

    subprocess.run(
        [sys.executable, "-c", "import sys, nearax; assert 'solvax' in sys.modules"],
        check=True,
        timeout=60,
    )


@pytest.mark.parametrize("wrap", [lambda f: f, jax.jit])
def test_largest_entry_derivative(wrap):
    def both(function, values, tangent):
        forward = wrap(lambda v, t: jax.jvp(function, (v,), (t,)))(values, tangent)
        return *forward, wrap(jax.grad(function))(values)

    tangent = jnp.array([1.0, 2.0, 4.0, 8.0])
    # Unique maximum, two tied entries, all tied (with a signed zero): the mean over the ties.
    for values, weights in (
        ([0.0, 3.0, 1.0, 2.0], [0, 1, 0, 0]),
        ([3.0, 1.0, 3.0, 2.0], [0.5, 0, 0.5, 0]),
        ([0.0, -0.0, 0.0, 0.0], [0.25, 0.25, 0.25, 0.25]),
    ):
        value, forward, reverse = both(_largest, jnp.array(values), tangent)
        assert value == max(values)
        np.testing.assert_allclose(forward, np.dot(weights, tangent), rtol=1e-15)
        np.testing.assert_allclose(reverse, weights, rtol=1e-15)
    # A zero residual follows JAX's rule for abs at zero; a NaN tangent elsewhere does not matter.
    expected = jax.jvp(lambda v: jnp.mean(jnp.abs(v)), (jnp.zeros(4),), (tangent,))[1]
    assert both(lambda v: _largest(jnp.abs(v)), jnp.zeros(4), tangent)[1] == expected
    assert both(_largest, jnp.array([0.0, 3.0, 1.0, 2.0]), tangent.at[0].set(jnp.nan))[1] == 2
    # An array of two axes under vmap.
    batch = jnp.array([[[1.0, 5.0], [2.0, 3.0]], [[1.0, 5.0], [7.0, 3.0]]])
    expected = [[[0, 1], [0, 0]], [[0, 0], [1, 0]]]
    np.testing.assert_array_equal(wrap(jax.vmap(jax.grad(_largest)))(batch), expected)
    # Second derivative of max(v**3).
    np.testing.assert_allclose(
        wrap(jax.hessian(lambda v: _largest(v**3)))(jnp.array([1.0, 2.0])), [[0, 0], [0, 12]]
    )


@pytest.mark.parametrize(
    "point", [(0.616, -0.00111, -12600.0, 0.171, 0.143), (0.568, -0.00216, -9890.0, 0.168, 0.171)]
)
def test_third_order_residual_derivatives(point):
    def residual(x):
        etabar, B2c, p2, rc, zs = x
        return nax.Qsc(
            rc=jnp.array([1, rc, 0.0102]),
            zs=jnp.array([0, zs, 0.0111]),
            nfp=2,
            etabar=etabar,
            B2c=B2c,
            p2=p2,
            I2=0.3,
            nphi=31,
            order="r3",
        ).third_order.flux_constraint_residual

    point = jnp.array(point)
    tangent = jnp.array([0.64, -0.001, 5e3, 0.031, 0.0616])
    value = jax.jit(residual)
    difference = (value(point + 1e-5 * tangent) - value(point - 1e-5 * tangent)) / 2e-5
    for wrap in (lambda f: f, jax.jit):
        forward = wrap(lambda x: jax.jvp(residual, (x,), (tangent,))[1])(point)
        reverse = wrap(jax.grad(residual))(point) @ tangent
        np.testing.assert_allclose([forward, reverse], difference, rtol=1e-4)
