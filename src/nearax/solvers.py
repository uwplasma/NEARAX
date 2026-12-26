"""NEARAX-specific nonlinear solver policy and reports."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
from solvax import linear_solve, root_solve

from nearax.models import LinearSolveReport, RootSolveReport

ArrayLike = Any


@dataclass(frozen=True)
class RootSolveOptions:
    """Tolerance and globalization policy for dense Newton root solves.

    Each residual row is also accepted when it is at the float rounding level
    of the solution, ``4 eps (|J| @ |x|)_i``; ``report.tolerance`` records the
    effective scalar threshold (the largest invoked row threshold when
    converged, or the tightest violated row threshold otherwise).

    ``exact_condition_number`` additionally reports the exact 2-norm condition
    number of the final Jacobian (an O(n^3) SVD); by default only the O(n^2)
    1-norm estimate is computed.
    """

    atol: float = 1e-13
    rtol: float = 1e-13
    step_tolerance: float = 1e-13
    max_steps: int = 20
    max_backtracking_steps: int = 12
    exact_condition_number: bool = False

    def __post_init__(self) -> None:
        if self.atol < 0 or self.rtol < 0 or self.step_tolerance < 0:
            raise ValueError("Root tolerances must be nonnegative.")
        if self.max_steps < 0 or self.max_backtracking_steps < 0:
            raise ValueError("Root iteration limits must be nonnegative.")


DEFAULT_ROOT_OPTIONS = RootSolveOptions()


@jax.custom_jvp
def _largest(values: jax.Array) -> jax.Array:
    """``jnp.max`` over all entries with a derivative that is safe under ``jax.jit``.

    JAX averages the tangents of the entries equal to the maximum. XLA can compute the
    entries twice with different rounding, so that none is equal and the derivative is
    silently wrong. Sorting first makes the comparison and the count read the same
    stored numbers. A NaN entry counts as the largest.
    """
    return jnp.max(values)


@_largest.defjvp
def _largest_jvp(primals, tangents):
    (values,), (tangent,) = primals, tangents
    flat = jax.lax.stop_gradient(jnp.ravel(values))
    ordered, position = jax.lax.sort_key_val(flat, jnp.arange(flat.size))
    tied = (ordered == ordered[-1]) | (jnp.arange(flat.size) == flat.size - 1)
    total = jnp.sum(jnp.where(tied, jnp.ravel(tangent)[position], 0))
    return _largest(values), total / jnp.sum(tied)


def _infinity_norm(value: jax.Array) -> jax.Array:
    return jnp.max(jnp.abs(value))


def _lu_condition_estimate(matrix: jax.Array, factors, iterations: int = 5) -> jax.Array:
    """Hager-Higham estimate of the 1-norm condition number from LU factors.

    Uses ``2 * iterations`` pairs of triangular solves, O(n^2) each, instead of
    the O(n^3) SVD behind ``jnp.linalg.cond``. The result is a lower bound on
    ``kappa_1(A) = |A|_1 |A^-1|_1``, in practice within a small factor of it.
    """

    n = matrix.shape[0]
    dtype = matrix.dtype

    def body(_, state):
        x, estimate = state
        y = jsl.lu_solve(factors, x)
        estimate = jnp.maximum(estimate, jnp.sum(jnp.abs(y)))
        z = jsl.lu_solve(factors, jnp.where(y >= 0, 1.0, -1.0).astype(dtype), trans=1)
        x = jax.nn.one_hot(jnp.argmax(jnp.abs(z)), n, dtype=dtype)
        return x, estimate

    x0 = jnp.full((n,), 1.0 / n, dtype=dtype)
    _, inverse_norm = jax.lax.fori_loop(0, iterations, body, (x0, jnp.zeros((), dtype)))
    matrix_norm = jnp.max(jnp.sum(jnp.abs(matrix), axis=0))
    return jnp.where(jnp.isfinite(inverse_norm), matrix_norm * inverse_norm, jnp.inf)


def _floating(value: ArrayLike) -> jax.Array:
    """Convert integers to the default float; keep the dtype of floats."""

    value = jnp.asarray(value)
    return value.astype(jnp.result_type(value, float))


def dense_newton_root(
    residual_function: Callable[[jax.Array], jax.Array],
    initial_guess: ArrayLike,
    *,
    options: RootSolveOptions = DEFAULT_ROOT_OPTIONS,
) -> tuple[jax.Array, RootSolveReport]:
    """Solve a small dense nonlinear system with damped Newton updates."""

    initial_guess = _floating(initial_guess)
    initial_residual = residual_function(initial_guess)
    initial_residual_norm = _infinity_norm(initial_residual)
    tolerance = jnp.maximum(options.atol, options.rtol * initial_residual_norm)
    dtype = initial_guess.dtype

    initial_state = (
        initial_guess,
        initial_residual,
        initial_residual_norm,
        jnp.asarray(jnp.inf, dtype=dtype),
        jnp.int32(0),
        jnp.int32(0),
        jnp.asarray(False),
    )

    def continue_iteration(state):
        x, residual, residual_norm, step_norm, iterations, _, line_search_failed = state
        finite = (
            jnp.all(jnp.isfinite(x)) & jnp.all(jnp.isfinite(residual)) & jnp.isfinite(residual_norm)
        )
        step_threshold = options.step_tolerance * (1 + _infinity_norm(x))
        return (
            (residual_norm > tolerance)
            & (iterations < options.max_steps)
            & (step_norm > step_threshold)
            & finite
            & ~line_search_failed
        )

    def newton_step(state):
        x, residual, residual_norm, _, iterations, total_backtracking, _ = state
        jacobian = jax.jacfwd(residual_function)(x)
        if initial_guess.ndim == 0:
            full_step = -residual / jacobian
        else:
            full_step = jnp.linalg.solve(jacobian, -residual)

        def candidate(damping):
            candidate_x = x + damping * full_step
            candidate_residual = residual_function(candidate_x)
            candidate_norm = _infinity_norm(candidate_residual)
            return candidate_x, candidate_residual, candidate_norm

        def acceptable(candidate_residual, candidate_norm):
            finite = jnp.all(jnp.isfinite(candidate_residual)) & jnp.isfinite(candidate_norm)
            return finite & (candidate_norm < residual_norm)

        damping0 = jnp.asarray(1.0, dtype=dtype)
        candidate_x0, candidate_residual0, candidate_norm0 = candidate(damping0)
        line_state0 = (damping0, candidate_x0, candidate_residual0, candidate_norm0, jnp.int32(0))

        def continue_backtracking(line_state):
            _, _, candidate_residual, candidate_norm, backtracking = line_state
            return ~acceptable(candidate_residual, candidate_norm) & (
                backtracking < options.max_backtracking_steps
            )

        def backtrack(line_state):
            damping, _, _, _, backtracking = line_state
            damping = 0.5 * damping
            candidate_x, candidate_residual, candidate_norm = candidate(damping)
            return (damping, candidate_x, candidate_residual, candidate_norm, backtracking + 1)

        damping, candidate_x, candidate_residual, candidate_norm, backtracking = jax.lax.while_loop(
            continue_backtracking, backtrack, line_state0
        )
        # Only a step that decreases the residual is accepted, so the returned iterate is
        # always the best one seen. A failed line search keeps the current iterate and stops.
        accepted = acceptable(candidate_residual, candidate_norm)
        return (
            jnp.where(accepted, candidate_x, x),
            jnp.where(accepted, candidate_residual, residual),
            jnp.where(accepted, candidate_norm, residual_norm),
            jnp.where(accepted, _infinity_norm(damping * full_step), 0.0),
            iterations + 1,
            total_backtracking + backtracking,
            ~accepted,
        )

    (x, residual, residual_norm, step_norm, iterations, backtracking_steps, line_search_failed) = (
        jax.lax.while_loop(continue_iteration, newton_step, initial_state)
    )
    finite = (
        jnp.all(jnp.isfinite(x)) & jnp.all(jnp.isfinite(residual)) & jnp.isfinite(residual_norm)
    )
    final_jacobian = jax.lax.stop_gradient(jax.jacfwd(residual_function)(x))
    # Rounding of the solution alone leaves per-row residual error ~ eps (|J| @ |x|)_i,
    # which grows with the grid for spectral derivatives without letting one large row
    # mask an unconverged small row. Accept four times that per row.
    stopped_x = jax.lax.stop_gradient(x)
    if initial_guess.ndim == 0:
        row_floor = 4 * jnp.finfo(dtype).eps * jnp.abs(final_jacobian) * jnp.abs(stopped_x)
    else:
        row_floor = 4 * jnp.finfo(dtype).eps * (jnp.abs(final_jacobian) @ jnp.abs(stopped_x))
    row_tolerance = jnp.where(jnp.isfinite(row_floor), jnp.maximum(tolerance, row_floor), tolerance)
    abs_residual = jnp.abs(residual)
    rows_converged = abs_residual <= row_tolerance
    converged = finite & jnp.all(rows_converged)
    invoked_tolerance = jnp.max(jnp.where(abs_residual > tolerance, row_tolerance, tolerance))
    violated_rows = finite & ~rows_converged
    violated_tolerance = jnp.where(
        jnp.any(violated_rows), jnp.min(jnp.where(violated_rows, row_tolerance, jnp.inf)), tolerance
    )
    effective_tolerance = jnp.where(converged, invoked_tolerance, violated_tolerance)
    line_search_failed = line_search_failed & ~converged
    step_threshold = options.step_tolerance * (1 + _infinity_norm(x))
    stagnated = finite & ~converged & ~line_search_failed & (step_norm <= step_threshold)
    jacobian_condition_number = None
    if initial_guess.ndim == 0:
        jacobian_condition_estimate = jnp.where(final_jacobian == 0, jnp.inf, 1.0)
    else:
        jacobian_condition_estimate = _lu_condition_estimate(
            final_jacobian, jsl.lu_factor(final_jacobian)
        )
        if options.exact_condition_number:
            jacobian_condition_number = jnp.linalg.cond(final_jacobian)
    report = RootSolveReport(
        initial_residual_norm=initial_residual_norm,
        residual_norm=residual_norm,
        tolerance=effective_tolerance,
        step_norm=step_norm,
        iterations=iterations,
        backtracking_steps=backtracking_steps,
        jacobian_condition_estimate=jacobian_condition_estimate,
        jacobian_condition_number=jacobian_condition_number,
        converged=converged,
        finite=finite,
        stagnated=stagnated,
        line_search_failed=line_search_failed,
    )
    return x, report


def _gate_derivative_array(array: jax.Array, valid: jax.Array) -> jax.Array:
    """Pass ``array`` where ``valid`` or zero; replace nonzero invalid entries with NaN."""

    nan = jnp.asarray(jnp.nan, dtype=array.dtype)
    return jnp.where(valid | (array == 0), array, nan)


@jax.custom_jvp
def _gate_tangent(value: jax.Array, valid: jax.Array) -> jax.Array:
    """Identity on values; first-order derivative gate for invalid solves.

    When ``valid`` is false, nonzero first-order tangents and cotangents become NaN
    while zero tangents and cotangents stay zero so masked fallbacks (e.g.
    ``jnp.where(report.converged, root, fallback)``) and independent parameters do not
    inherit ``0 * NaN = NaN`` from an invalid solve. On invalid inputs this is a
    first-order convention (``custom_linear_solve`` maps nonzero tangents to NaN
    rather than solving ``I x = tangent``).
    """

    return value


@_gate_tangent.defjvp
def _gate_tangent_jvp(primals, tangents):
    value, valid = primals
    tangent, _ = tangents
    valid = jax.lax.stop_gradient(jnp.asarray(valid, dtype=jnp.bool_))
    gate = lambda _operator, array: _gate_derivative_array(array, valid)  # noqa: E731
    solve = lambda t: jax.lax.custom_linear_solve(lambda x: x, t, gate, transpose_solve=gate)  # noqa: E731
    # Inside cond an unused solve gets zero cotangents; JAX 0.6 fails without them.
    return value, jax.lax.cond(True, solve, lambda t: t, tangent)


def implicit_dense_root(
    residual_function: Callable[[jax.Array], jax.Array],
    initial_guess: ArrayLike,
    *,
    options: RootSolveOptions = DEFAULT_ROOT_OPTIONS,
) -> tuple[jax.Array, RootSolveReport]:
    """Solve once with dense Newton and differentiate the converged equation.

    Newton runs as the solver inside SOLVAX's custom root, which JAX never
    differentiates, so JVPs and VJPs use the implicit function theorem rather
    than the iteration history. The implicit derivative is valid only at a converged
    root with a regular (finite-condition) Jacobian; otherwise every nonzero
    first-order tangent and cotangent entry of the returned root is NaN and zero
    entries stay zero, so a failed solve cannot silently supply a usable gradient.
    Check ``report.converged`` on the primal path.

    For second derivatives where a failed solve is masked with ``jnp.where``, use
    ``jax.jacfwd(jax.jacfwd(f))``. Orders with reverse mode can give NaN there, for
    example at a singular Jacobian.
    """

    dtypes = None

    def newton(function, guess):
        nonlocal dtypes
        root, report = dense_newton_root(function, guess, options=options)
        dtypes = jax.tree.map(lambda leaf: leaf.dtype, report)
        # JAX before 0.7 accepts only floating auxiliary output here.
        return root, jax.tree.map(lambda leaf: leaf.astype(root.dtype), report)

    root, report = root_solve(residual_function, _floating(initial_guess), newton, has_aux=True)
    report = jax.tree.map(lambda leaf, dtype: leaf.astype(dtype), report, dtypes)
    regular = report.converged & jnp.isfinite(report.jacobian_condition_estimate)
    return _gate_tangent(root, jax.lax.stop_gradient(regular)), report


_MAX_ROUNDOFF_TOLERANCE_FACTOR = 10.0


def _linear_columns_converged(
    matrix: jax.Array,
    solution: jax.Array,
    right_hand_side: jax.Array,
    column_residual_norms: jax.Array,
    column_rhs_norms: jax.Array,
    *,
    residual_tolerance: float,
    well_conditioned: jax.Array,
) -> jax.Array:
    """Whether every column meets ``residual_tolerance`` or its capped float64 roundoff floor.

    The base acceptance check is always the column relative residual ratio
    ``||r_j||_inf / max(||b_j||_inf, tiny) <= residual_tolerance``. In 64-bit
    (or wider) floating point, when ``residual_tolerance > 0`` and
    ``well_conditioned`` holds, an extra operator-scaled roundoff allowance of
    ``max(4, n) * eps * (||A||_inf ||x_j||_inf + ||b_j||_inf)`` (Higham,
    *Accuracy and Stability of Numerical Algorithms*, Ch. 7) also applies,
    capped at ``10 * residual_tolerance * max(||b_j||_inf, tiny)`` so large
    ``n * eps * kappa`` cannot open the tangent gate on inaccurate solves and
    tight user tolerances are respected. For lower precisions (such as
    ``float32``), ill-conditioned solves, or ``residual_tolerance == 0``, only
    the extra allowance is disabled and the base ratio check still applies.
    """

    dtype = jnp.result_type(solution, right_hand_side)
    finfo = jnp.finfo(dtype)
    rhs_scale = jnp.maximum(column_rhs_norms, finfo.tiny)
    base_ok = (column_residual_norms / rhs_scale) <= residual_tolerance
    if finfo.bits < 64:
        return jnp.all(base_ok)
    stopped_matrix = jax.lax.stop_gradient(matrix)
    stopped_solution = jax.lax.stop_gradient(solution)
    stopped_rhs = jax.lax.stop_gradient(right_hand_side)
    matrix_norm = jnp.max(jnp.sum(jnp.abs(stopped_matrix), axis=1))
    solution_norms = jnp.max(jnp.abs(stopped_solution), axis=0)
    rhs_norms = jnp.max(jnp.abs(stopped_rhs), axis=0)
    roundoff_factor = max(4.0, float(stopped_matrix.shape[0])) * finfo.eps
    raw_roundoff_floor = roundoff_factor * (matrix_norm * solution_norms + rhs_norms)
    roundoff_cap = _MAX_ROUNDOFF_TOLERANCE_FACTOR * residual_tolerance * rhs_scale
    roundoff_floor = jnp.minimum(raw_roundoff_floor, roundoff_cap)
    use_floor = (residual_tolerance > 0) & jax.lax.stop_gradient(well_conditioned)
    floor_ok = use_floor & jnp.isfinite(roundoff_floor) & (column_residual_norms <= roundoff_floor)
    return jnp.all(base_ok | floor_ok)


def implicit_dense_linear_solve(
    matrix: ArrayLike,
    right_hand_side: ArrayLike,
    *,
    residual_tolerance: float = 1e-11,
    condition_limit: float = 1e12,
    exact_condition_number: bool = False,
) -> tuple[jax.Array, LinearSolveReport]:
    """Solve a dense system with implicit JVP/VJP rules and diagnostics.

    Accepts a 1-D ``(n,)`` or 2-D ``(n, k)`` ``right_hand_side``. One LU
    factorization serves the primal solve, the transposed (adjoint) solve of
    reverse mode, and the 1-norm condition estimate used for
    ``well_conditioned``; the exact 2-norm condition number (an SVD) is
    computed only with ``exact_condition_number=True``.
    Derivatives are attached only when the solve converged (finite solution,
    and each column relative residual within ``residual_tolerance`` or, for
    well-conditioned 64-bit solves with ``residual_tolerance > 0``, its
    operator/solution roundoff floor capped at ``10 * residual_tolerance``);
    otherwise tangents and cotangents of the solution are NaN.
    """

    if residual_tolerance < 0:
        raise ValueError("residual_tolerance must be nonnegative.")
    if condition_limit <= 0:
        raise ValueError("condition_limit must be positive.")

    matrix = jnp.asarray(matrix)
    right_hand_side = jnp.asarray(right_hand_side)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("matrix must be square.")
    if (
        right_hand_side.ndim not in (1, 2)
        or right_hand_side.shape[0] != matrix.shape[0]
        or (right_hand_side.ndim == 2 and right_hand_side.shape[1] == 0)
    ):
        raise ValueError("right_hand_side must be 1-D or 2-D and match the matrix dimension.")

    factors = jsl.lu_factor(jax.lax.stop_gradient(matrix))
    matvec = lambda value: matrix @ value  # noqa: E731
    transpose_matvec = lambda value: matrix.T @ value  # noqa: E731
    primal_solver = lambda _operator, value: jsl.lu_solve(factors, value)  # noqa: E731
    transpose_solver = lambda _operator, value: jnp.where(  # noqa: E731
        jnp.all(value == 0), jnp.zeros_like(value), jsl.lu_solve(factors, value, trans=1)
    )
    solution = linear_solve(
        matvec,
        right_hand_side,
        primal_solver,
        transpose_matvec=transpose_matvec,
        transpose_solver=transpose_solver,
    )
    residual = matrix @ solution - right_hand_side
    column_residual_norms = jnp.max(jnp.abs(residual), axis=0)
    column_rhs_norms = jnp.max(jnp.abs(right_hand_side), axis=0)
    column_relative_residuals = column_residual_norms / jnp.maximum(
        column_rhs_norms, jnp.finfo(right_hand_side.dtype).tiny
    )
    residual_norm = jnp.max(column_residual_norms)
    relative_residual_norm = jnp.max(column_relative_residuals)
    condition_estimate = _lu_condition_estimate(jax.lax.stop_gradient(matrix), factors)
    condition_number = (
        jnp.linalg.cond(jax.lax.stop_gradient(matrix)) if exact_condition_number else None
    )
    finite = (
        jnp.all(jnp.isfinite(solution))
        & jnp.isfinite(residual_norm)
        & jnp.isfinite(condition_estimate)
    )
    well_conditioned = finite & (condition_estimate <= condition_limit)
    converged = finite & _linear_columns_converged(
        matrix,
        solution,
        right_hand_side,
        column_residual_norms,
        column_rhs_norms,
        residual_tolerance=residual_tolerance,
        well_conditioned=well_conditioned,
    )
    solution = _gate_tangent(solution, jax.lax.stop_gradient(converged))
    report = LinearSolveReport(
        residual_norm=residual_norm,
        relative_residual_norm=relative_residual_norm,
        condition_estimate=condition_estimate,
        condition_number=condition_number,
        finite=finite,
        converged=converged,
        well_conditioned=well_conditioned,
    )
    return solution, report
