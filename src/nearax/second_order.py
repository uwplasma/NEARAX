"""Second-order near-axis coefficients, Landreman and Sengupta 2019, appendix A.2.

Equation numbers below are theirs. Primes and ``D`` are derivatives in the Boozer angle
``varphi``, ``B0`` is the on-axis field, ``Bbar`` the signed constant in
``psi = Bbar r**2 / 2`` and ``lp = |G0| / B0``.
"""

import warnings
from collections.abc import Callable
from dataclasses import dataclass, replace
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from nearax.models import LinearSolveReport, NearAxisSolution, SecondOrderData
from nearax.solvers import (
    _gate_tangent,
    _infinity_norm,
    _largest,
    _linear_columns_converged,
    implicit_dense_linear_solve,
)
from nearax.spectral import (
    _untwist,
    even_periodic_spline,
    fourier_interpolate,
    odd_periodic_spline,
    periodic_antiderivative,
)

MU0 = 4e-7 * jnp.pi


def _safe_sqrt(value: jax.Array) -> jax.Array:
    """Square root with finite zero derivative at ``value == 0``."""

    is_zero = value == 0
    return jnp.where(is_zero, 0.0, jnp.sqrt(jnp.where(is_zero, 1.0, value)))


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class SecondOrderResiduals:
    """Residuals of the four coupled second-order equations."""

    force_balance_1: jax.Array
    force_balance_2: jax.Array
    area_constraint_1: jax.Array
    area_constraint_2: jax.Array

    @property
    def maximum_absolute(self) -> jax.Array:
        """Maximum absolute collocation residual across all four equations."""

        return jnp.max(
            jnp.abs(
                jnp.stack(
                    (
                        self.force_balance_1,
                        self.force_balance_2,
                        self.area_constraint_1,
                        self.area_constraint_2,
                    )
                )
            )
        )


def _prepare_second_order(first_order: NearAxisSolution) -> SimpleNamespace:
    """Everything in (A27)-(A52) fixed before ``X2`` and ``Y2``; ``B2k = B0 (kappa X2k + T2k)``."""

    inputs, geometry = first_order.inputs, first_order.geometry
    D, lp, dvp = geometry.d_d_varphi, geometry.abs_G0_over_B0, geometry.d_varphi_d_phi
    kappa, tau = geometry.curvature, geometry.torsion
    X1s, X1c = first_order.X1s, first_order.X1c
    Y1s, Y1c = first_order.Y1s, first_order.Y1c
    iotaN, G0 = first_order.iotaN, first_order.G0
    Bbar = inputs.spsi * inputs.B0
    B0 = inputs.B0 if first_order.qi is None else first_order.qi.B0
    mean_inverse_B2 = jnp.sum(dvp / B0**2) / jnp.sum(dvp)  # average over varphi, not phi

    beta_1_report = None
    if first_order.qi is None:  # constant B0: beta_0 = beta_1c = 0 and (A54)
        beta_0 = beta_1c = jnp.asarray(0.0, dtype=X1c.dtype)
        sign_product = inputs.sG * inputs.spsi
        beta_1s = -4 * sign_product * MU0 * inputs.p2 * inputs.etabar * lp / (iotaN * B0**2)
    else:
        period = 2 * jnp.pi / inputs.axis.nfp
        pressure = MU0 * inputs.p2 * G0 / Bbar
        beta_0 = periodic_antiderivative(  # (A51)
            2 * pressure * (1 / B0**2 - mean_inverse_B2) * dvp, period=period
        )
        beta_0 = beta_0 - fourier_interpolate(beta_0, -geometry.samples.phi[0], period=period)
        identity = jnp.eye(X1c.size)
        beta_1, beta_1_report = implicit_dense_linear_solve(  # (A52)
            jnp.block([[D, iotaN * identity], [-iotaN * identity, D]]),
            (-4 * pressure * kappa / B0**2 * jnp.stack((X1c, X1s))).ravel(),
        )
        beta_1c, beta_1s = jnp.split(beta_1, 2)

    V1 = X1s**2 + X1c**2 + Y1s**2 + Y1c**2
    V2 = 2 * (X1s * X1c + Y1s * Y1c)
    V3 = X1c**2 - X1s**2 + Y1c**2 - Y1s**2
    Z20 = beta_0 * Bbar * lp / (2 * G0) - D @ V1 / (8 * lp)
    Z2s = -(D @ V2 - 2 * iotaN * V3) / (8 * lp)
    Z2c = -(D @ V3 + 2 * iotaN * V2) / (8 * lp)

    qs = D @ X1s - iotaN * X1c - Y1s * tau * lp
    qc = D @ X1c + iotaN * X1s - Y1c * tau * lp
    rs = D @ Y1s - iotaN * Y1c + X1s * tau * lp
    rc = D @ Y1c + iotaN * Y1s + X1c * tau * lp
    # (A34)-(A36), solved for the field harmonics
    T20 = (
        kappa**2 * (X1c**2 + X1s**2) / 2
        - D @ Z20 / lp
        - MU0 * inputs.p2 * mean_inverse_B2
        - (qs**2 + qc**2 + rs**2 + rc**2) / (4 * lp**2)
    )
    T2s = (
        kappa**2 * X1c * X1s - (D @ Z2s - 2 * iotaN * Z2c) / lp - (qc * qs + rc * rs) / (2 * lp**2)
    )
    T2c = (
        kappa**2 * (X1c**2 - X1s**2) / 2
        - (D @ Z2c + 2 * iotaN * Z2s) / lp
        - (qc**2 - qs**2 + rc**2 - rs**2) / (4 * lp**2)
    )
    G2 = -MU0 * inputs.p2 * G0 * mean_inverse_B2 - first_order.iota * inputs.I2  # (A50)
    return SimpleNamespace(
        **dict(D=D, lp=lp, B0=B0, Bbar=Bbar, G0=G0, sG=inputs.sG, I2=inputs.I2, iotaN=iotaN),
        **dict(kappa=kappa, tau=tau, X1s=X1s, X1c=X1c, Y1s=Y1s, Y1c=Y1c, V1=V1, V2=V2, V3=V3),
        **dict(Z20=Z20, Z2s=Z2s, Z2c=Z2c, beta_0=beta_0, beta_1c=beta_1c, beta_1s=beta_1s),
        **dict(T20=T20, T2s=T2s, T2c=T2c, G2=G2, beta_1_report=beta_1_report),
    )


def _area_constraints(e: SimpleNamespace, X20, Y20, Y2s, Y2c, X2s, X2c):
    """(A32) and (A33), right side minus left side."""

    half_jacobian = e.sG * e.Bbar / (2 * e.B0) * e.kappa
    first = (
        e.X1c * (Y20 - Y2c)
        - e.X1s * Y2s
        + X2s * e.Y1s
        + (X2c - X20) * e.Y1c
        + half_jacobian * e.X1s
    )
    second = (
        e.X1c * Y2s
        - e.X1s * (Y20 + Y2c)
        + (X20 + X2c) * e.Y1s
        - X2s * e.Y1c
        + half_jacobian * e.X1c
    )
    return first, second


def _force_balance(e: SimpleNamespace, fields, X2s, X2c, derivatives=None):
    """(A41) and (A42), with (A43)-(A48); ``fields = (X20, Y20, Y2s, Y2c)``."""

    X20, Y20, Y2s, Y2c = fields
    dX20, dY20, dY2s, dY2c = derivatives or [e.D @ f for f in fields]
    D, lp, iotaN = e.D, e.lp, e.iotaN
    X1s, X1c, Y1s, Y1c = e.X1s, e.X1c, e.Y1s, e.Y1c
    Z20, Z2s, Z2c = e.Z20, e.Z2s, e.Z2c
    twist, bend, half = e.tau * lp, e.kappa * lp, e.kappa / 2
    G, current = 4 * e.G0 / e.Bbar, e.I2 / e.Bbar * lp  # both use the constant Bbar
    b0, b1c, b1s = e.beta_0 * lp, e.beta_1c * lp / 2, e.beta_1s * lp / 2

    fX0 = (
        dX20
        - twist * Y20
        + bend * Z20
        - G * (Y2c * Z2s - Y2s * Z2c)
        - current * (half * (X1s * Y1s + X1c * Y1c) - 2 * Y20)
        - b0 * half * (X1s * Y1c - X1c * Y1s)
        - (b1c * Y1s - b1s * Y1c)
    )
    fXs = (
        D @ X2s
        - 2 * iotaN * X2c
        - twist * Y2s
        + bend * Z2s
        - G * (-Y20 * Z2c + Y2c * Z20)
        - current * (half * (X1s * Y1c + X1c * Y1s) - 2 * Y2s)
        - b0 * (-2 * Y2c + half * (X1c * Y1c - X1s * Y1s))
        - (b1s * Y1s - b1c * Y1c)
    )
    fXc = (
        D @ X2c
        + 2 * iotaN * X2s
        - twist * Y2c
        + bend * Z2c
        - G * (Y20 * Z2s - Y2s * Z20)
        - current * (half * (X1c * Y1c - X1s * Y1s) - 2 * Y2c)
        - b0 * (2 * Y2s - half * (X1c * Y1s + X1s * Y1c))
        - (b1c * Y1s + b1s * Y1c)
    )
    fY0 = (
        dY20
        + twist * X20
        - G * (X2s * Z2c - X2c * Z2s)
        - current * (-half * (X1s**2 + X1c**2) + 2 * X20)
        - (b1s * X1c - b1c * X1s)
    )
    fYs = (
        dY2s
        - 2 * iotaN * Y2c
        + twist * X2s
        - G * (X20 * Z2c - X2c * Z20)
        - current * (-e.kappa * X1s * X1c + 2 * X2s)
        - b0 * (2 * X2c + half * (X1s**2 - X1c**2))
        - (b1c * X1c - b1s * X1s)
    )
    fYc = (
        dY2c
        + 2 * iotaN * Y2s
        + twist * X2c
        - G * (X2s * Z20 - X20 * Z2s)
        - current * (half * (X1s**2 - X1c**2) + 2 * X2c)
        - b0 * (-2 * X2s + e.kappa * X1s * X1c)
        + (b1c * X1s + b1s * X1c)
    )
    first = -X1s * fX0 + X1c * fXs - X1s * fXc - Y1s * fY0 + Y1c * fYs - Y1s * fYc
    second = -X1c * fX0 + X1s * fXs + X1c * fXc - Y1c * fY0 + Y1s * fYs + Y1c * fYc
    return first, second


def _solve_area(e: SimpleNamespace, X20, Y20, X2s, X2c):
    """``Y2s, Y2c`` from the area constraints, point by point."""

    zero = jnp.zeros_like(X20)
    area_1, area_2 = _area_constraints(e, X20, Y20, zero, zero, X2s, X2c)
    determinant = e.X1c**2 + e.X1s**2
    Y2s = (e.X1s * area_1 - e.X1c * area_2) / determinant
    Y2c = (e.X1c * area_1 + e.X1s * area_2) / determinant
    return Y2s, Y2c


def _linear_system(e: SimpleNamespace, u, X2s, X2c):
    """Force balance at ``u = (X20, Y20)``, ``Y2`` from the area constraints; affine in ``u``."""

    X20, Y20 = jnp.split(u, 2)
    fields = (X20, Y20, *_solve_area(e, X20, Y20, X2s, X2c))
    force = _force_balance(e, fields, X2s, X2c)
    return jnp.concatenate(force), *fields[2:]


def _matrix(e: SimpleNamespace) -> jax.Array:
    """``diag(c0) + diag(c1) D + diag(c2) D diag(a)``: only ``D`` couples grid points."""

    zero, one = jnp.zeros_like(e.X1c), jnp.ones_like(e.X1c)
    none = (zero,) * 4
    _, area = jax.linearize(lambda X20, Y20: _solve_area(e, X20, Y20, zero, zero), zero, zero)
    _, force = jax.linearize(
        lambda f, df: jnp.stack(_force_balance(e, f, zero, zero, df)), none, none
    )
    of_dY2s = force(none, (zero, zero, one, zero))
    of_dY2c = force(none, (zero, zero, zero, one))

    def column(X20, Y20):  # the two blocks of one unknown, chosen by ones
        a_s, a_c = area(X20, Y20)  # dY2 / du
        local = force((X20, Y20, a_s, a_c), none)
        of_du = force(none, (X20, Y20, zero, zero))
        return jnp.concatenate(
            [
                jnp.diag(c0) + c1[:, None] * e.D + s[:, None] * e.D * a_s + c[:, None] * e.D * a_c
                for c0, c1, s, c in zip(local, of_du, of_dY2s, of_dY2c, strict=True)
            ]
        )

    return jnp.concatenate((column(one, zero), column(zero, one)), axis=1)


def _right_hand_side(e: SimpleNamespace, X2s, X2c) -> jax.Array:
    return -_linear_system(e, jnp.zeros(2 * e.X1c.size), X2s, X2c)[0]


def _solve_given_X2(first_order: NearAxisSolution, X2s: jax.Array, X2c: jax.Array):
    """Second order with explicit ``(X2s, X2c)`` arrays (used by unit tests)."""

    e = _prepare_second_order(first_order)
    u, report = implicit_dense_linear_solve(_matrix(e), _right_hand_side(e, X2s, X2c))
    X20, Y20 = jnp.split(u, 2)
    _, Y2s, Y2c = _linear_system(e, u, X2s, X2c)
    pairs = dict(B20=(X20, e.T20), B2s=(X2s, e.T2s), B2c=(X2c, e.T2c))
    fields = {name: e.B0 * (e.kappa * X + T) for name, (X, T) in pairs.items()}
    fields |= dict(X20=X20, Y20=Y20, Y2s=Y2s, Y2c=Y2c, Z20=e.Z20, Z2s=e.Z2s, Z2c=e.Z2c)
    fields |= dict(beta_0=e.beta_0, beta_1c=e.beta_1c, beta_1s=e.beta_1s, G2=e.G2)
    return fields, report, e.beta_1_report


def _qi_X2_profiles(first_order: NearAxisSolution) -> tuple[jax.Array, jax.Array]:
    """Evaluate stellarator-symmetric QI ``(X2s, X2c)`` on the Boozer-angle grid.

    ``X2c`` is odd in ``varphi`` (sine modes plus optional odd periodic degree-7
    spline on interior half-period knots) and ``X2s`` is even (cosine modes plus
    optional even periodic degree-7 spline on ``[0, pi/nfp]``).
    """

    inputs = first_order.inputs
    nfp = inputs.axis.nfp
    varphi = first_order.geometry.varphi
    x2c_modes = jnp.atleast_1d(inputs.X2c_vals)
    x2s_modes = jnp.atleast_1d(inputs.X2s_vals)
    X2c = jnp.sin(varphi[:, None] * nfp * jnp.arange(x2c_modes.size)) @ x2c_modes
    if (spline_c := inputs.X2c_spline.size) > 0:
        knot_c = jnp.pi / nfp / (spline_c + 1)
        X2c = X2c + odd_periodic_spline(inputs.X2c_spline, varphi / knot_c)
    X2s = jnp.cos(varphi[:, None] * nfp * jnp.arange(x2s_modes.size)) @ x2s_modes
    if (spline_s := inputs.X2s_spline.size) > 0:
        knot_s = jnp.pi / nfp / (spline_s - 1)
        X2s = X2s + even_periodic_spline(inputs.X2s_spline, varphi / knot_s)
    return X2s, X2c


def _qi_dB0_safe(B0: jax.Array, D: jax.Array) -> jax.Array:
    """Return ``D @ B0``, rejecting degenerate flat ``B0`` and guarding AD denominators.

    Second-order QI formulas assume a single magnetic well with simple turning
    points at ``varphi = 0`` and ``varphi = pi / nfp`` (off the shifted grid).
    """

    dB0 = D @ B0
    if not isinstance(dB0, jax.core.Tracer):
        scale = max(float(np.max(np.abs(np.asarray(B0)))), 1.0)
        dB0_np = np.abs(np.asarray(dB0))
        if float(np.max(dB0_np)) <= 1e-12 * scale:
            raise ValueError(
                "Second-order QI formulas require a non-constant B0(varphi) with simple "
                "turning points (B0' vanishes identically)."
            )
        if float(np.min(dB0_np)) <= 1e-14 * scale:
            raise ValueError(
                "B0'(varphi) vanishes on a grid node: second-order QI formulas assume simple "
                "turning points at varphi = 0 and pi/nfp."
            )
    eps = 1e-14
    return jnp.where(jnp.abs(dB0) > eps, dB0, jnp.where(dB0 >= 0, eps, -eps))


def _qi_second_order_numerator(solution: NearAxisSolution) -> tuple[SimpleNamespace, jax.Array]:
    """Return prepared r2 terms and the numerator ``N(varphi) = B0 kappa X2c_qi``."""

    if solution.qi is None:
        raise ValueError("Second-order QI construction requires a Qic solution.")
    e = _prepare_second_order(solution)
    B0 = e.B0
    dB0 = _qi_dB0_safe(B0, e.D)
    d = solution.qi.d
    alpha = solution.qi.alpha
    c2a, s2a = jnp.cos(2 * alpha), jnp.sin(2 * alpha)
    # B2c_qi = B0 * kappa * X2c_qi + B0 * (T2c cos 2a + T2s sin 2a)
    # Setting B2c_qi = 0.25 * d/dvarphi (B0^2 d^2 / B0') gives exact discrete agreement with
    # qi_second_order_diagnostics on any grid size.
    B2c_qi_target = 0.25 * (e.D @ (B0**2 * d**2 / dB0))
    numerator = B2c_qi_target - B0 * (e.T2c * c2a + e.T2s * s2a)
    return e, numerator


def _turning_point_values(
    solution: NearAxisSolution, numerator: jax.Array
) -> tuple[jax.Array, jax.Array]:
    period = 2 * jnp.pi / solution.inputs.axis.nfp
    phi0 = solution.geometry.samples.phi[0]
    targets = jnp.stack((-phi0, 0.5 * period - phi0))
    values = fourier_interpolate(numerator, targets, period=period)
    return values, jnp.sum(values**2)


def qi_turning_point_consistency(solution: NearAxisSolution) -> tuple[jax.Array, jax.Array]:
    """Evaluate the second-order QI turning-point regularity condition at ``varphi = 0, pi/nfp``.

    Assumes simple turning points at ``varphi = 0`` and ``varphi = pi / nfp``.
    Returns ``(values, residual)`` where ``values`` has shape ``(2,)`` and
    ``residual = sum(values**2)``. Vanishing values ensure ``X2c_qi = N / (B0 kappa)``
    is nonsingular across the curvature zeros.
    """

    _, numerator = _qi_second_order_numerator(solution)
    return _turning_point_values(solution, numerator)


def evaluate_qi_X2(
    solution: NearAxisSolution, *, X2s_qi: jax.Array | float = 0.0
) -> tuple[jax.Array, jax.Array]:
    """Analytically construct ``(X2c, X2s)`` satisfying the second-order QI ``B2c_qi`` condition.

    Assumes a single well with simple turning points at ``varphi = 0`` and
    ``varphi = pi / nfp``. Emits a ``UserWarning`` when evaluated concretely on a
    first-order solution with a large turning-point residual. ``X2s_qi`` is the
    free even shaping profile in the QI frame (scalar or grid array of length ``nphi``).
    """

    e, numerator = _qi_second_order_numerator(solution)
    _, tp_residual = _turning_point_values(solution, numerator)
    if not isinstance(tp_residual, jax.core.Tracer) and float(tp_residual) > 1e-4:
        warnings.warn(
            f"Large QI turning-point residual ({float(tp_residual):.3e}): analytical X2c "
            "may be spiky near curvature zeros.",
            UserWarning,
            stacklevel=2,
        )
    denom = e.B0 * e.kappa
    eps = 1e-14
    safe_denom = jnp.where(jnp.abs(denom) > eps, denom, jnp.where(denom >= 0, eps, -eps))
    X2c_qi = numerator / safe_denom
    X2s_qi_arr = jnp.broadcast_to(jnp.asarray(X2s_qi, dtype=X2c_qi.dtype), X2c_qi.shape)
    X2s, X2c = _untwist(X2s_qi_arr, X2c_qi, 2 * solution.qi.alpha)
    return X2c, X2s


def project_qi_X2_splines(
    solution: NearAxisSolution,
    *,
    n_knots_c: int = 8,
    n_knots_s: int = 9,
    X2s_qi: jax.Array | float = 0.0,
) -> tuple[jax.Array, jax.Array]:
    """Project the analytical QI ``(X2c, X2s)`` profiles onto periodic degree-7 spline knots.

    Uses a rank-safe weighted least-squares solve (``jnp.linalg.lstsq``) and
    requires ``1 <= n_knots_c <= nphi`` and ``2 <= n_knots_s <= nphi``.
    Returns ``(X2c_spline, X2s_spline)`` directly passable to :func:`nearax.Qic`.
    """

    if solution.qi is None:
        raise ValueError("Second-order QI construction requires a Qic solution.")
    n_samples = int(solution.geometry.varphi.size)
    for name, val, lo in (("n_knots_c", n_knots_c, 1), ("n_knots_s", n_knots_s, 2)):
        if not isinstance(val, int) or isinstance(val, bool) or not (lo <= val <= n_samples):
            raise ValueError(f"{name} must be an integer in [{lo}, {n_samples}].")
    X2c, X2s = evaluate_qi_X2(solution, X2s_qi=X2s_qi)
    nfp = solution.inputs.axis.nfp
    varphi = solution.geometry.varphi
    knot_c = jnp.pi / nfp / (n_knots_c + 1)
    knot_s = jnp.pi / nfp / (n_knots_s - 1)
    basis_c = jax.jacfwd(lambda v: odd_periodic_spline(v, varphi / knot_c))(
        jnp.zeros(n_knots_c, dtype=X2c.dtype)
    )
    basis_s = jax.jacfwd(lambda v: even_periodic_spline(v, varphi / knot_s))(
        jnp.zeros(n_knots_s, dtype=X2s.dtype)
    )
    sqrt_w = jnp.sqrt(jnp.abs(solution.geometry.d_varphi_d_phi))
    X2c_spline, *_ = jnp.linalg.lstsq(basis_c * sqrt_w[:, None], X2c * sqrt_w, rcond=None)
    X2s_spline, *_ = jnp.linalg.lstsq(basis_s * sqrt_w[:, None], X2s * sqrt_w, rcond=None)
    return X2c_spline, X2s_spline


def _prepare_quasisymmetric(first_order: NearAxisSolution):
    """Equations, ``X2s`` and ``X2c`` at ``B2c = 0``, from (A35) and (A36)."""

    if first_order.qi is not None:
        raise ValueError(
            "B2c elimination and B2-prescribed second order apply to quasisymmetric fields only; "
            "for quasi-isodynamic fields prescribe X2c_vals and X2s_vals in nearax.Qic."
        )
    e = _prepare_second_order(first_order)
    X2s = (first_order.inputs.B2s / e.B0 - e.T2s) / e.kappa
    return e, X2s, -e.T2c / e.kappa


def _finalize_second_order(
    first_order: NearAxisSolution,
    e: SimpleNamespace,
    *,
    X2s: jax.Array,
    X2c: jax.Array,
    u: jax.Array,
    linear_report: LinearSolveReport,
    attach_diagnostics: bool = False,
) -> NearAxisSolution:
    """Assemble ``SecondOrderData`` and optional diagnostics from ``u = (X20, Y20)``."""

    inputs = first_order.inputs
    geometry = first_order.geometry
    D = geometry.d_d_varphi
    X1c = first_order.X1c
    Y1s = first_order.Y1s
    Y1c = first_order.Y1c
    curvature = first_order.curvature
    torsion = first_order.torsion

    X20, Y20 = jnp.split(u, 2)
    _, Y2s, Y2c = _linear_system(e, u, X2s, X2c)
    B20 = e.B0 * (e.kappa * X20 + e.T20)
    if first_order.qi is None:
        B2c, B2s = inputs.B2c, inputs.B2s
    else:
        B2c = e.B0 * (e.kappa * X2c + e.T2c)
        B2s = e.B0 * (e.kappa * X2s + e.T2s)

    weights = geometry.d_varphi_d_phi  # averages over the Boozer angle
    B20_mean = jnp.sum(B20 * weights) / jnp.sum(weights)
    B20_anomaly = B20 - B20_mean
    B20_residual = _safe_sqrt(jnp.sum(B20_anomaly**2 * weights) / jnp.sum(weights)) / inputs.B0
    B20_variation = _largest(B20) + _largest(-B20)
    N_helicity = -first_order.helicity * inputs.axis.nfp

    d_X1c_d_varphi = D @ X1c
    d_Y1c_d_varphi = D @ Y1c
    d_Y1s_d_varphi = D @ Y1s
    untwisting_angle = -first_order.helicity * inputs.axis.nfp * first_order.varphi
    phase = 2 * untwisting_angle
    X2s_untwisted, X2c_untwisted = _untwist(X2s, X2c, phase)
    Y2s_untwisted, Y2c_untwisted = _untwist(Y2s, Y2c, phase)
    Z2s_untwisted, Z2c_untwisted = _untwist(e.Z2s, e.Z2c, phase)
    second_order = SecondOrderData(
        linear_report=linear_report,
        V1=e.V1,
        V2=e.V2,
        V3=e.V3,
        X20=X20,
        X2s=X2s,
        X2c=X2c,
        Y20=Y20,
        Y2s=Y2s,
        Y2c=Y2c,
        Z20=e.Z20,
        Z2s=e.Z2s,
        Z2c=e.Z2c,
        beta_0=e.beta_0,
        beta_1c=e.beta_1c,
        beta_1s=e.beta_1s,
        B20=B20,
        B2c=B2c,
        B2s=B2s,
        B20_mean=B20_mean,
        B20_anomaly=B20_anomaly,
        B20_residual=B20_residual,
        B20_variation=B20_variation,
        G2=e.G2,
        N_helicity=N_helicity,
        d_curvature_d_varphi=D @ curvature,
        d_torsion_d_varphi=D @ torsion,
        d_X20_d_varphi=D @ X20,
        d_X2s_d_varphi=D @ X2s,
        d_X2c_d_varphi=D @ X2c,
        d_Y20_d_varphi=D @ Y20,
        d_Y2s_d_varphi=D @ Y2s,
        d_Y2c_d_varphi=D @ Y2c,
        d_Z20_d_varphi=D @ e.Z20,
        d_Z2s_d_varphi=D @ e.Z2s,
        d_Z2c_d_varphi=D @ e.Z2c,
        d2_X1c_d_varphi2=D @ d_X1c_d_varphi,
        d2_Y1c_d_varphi2=D @ d_Y1c_d_varphi,
        d2_Y1s_d_varphi2=D @ d_Y1s_d_varphi,
        X20_untwisted=X20,
        X2s_untwisted=X2s_untwisted,
        X2c_untwisted=X2c_untwisted,
        Y20_untwisted=Y20,
        Y2s_untwisted=Y2s_untwisted,
        Y2c_untwisted=Y2c_untwisted,
        Z20_untwisted=e.Z20,
        Z2s_untwisted=Z2s_untwisted,
        Z2c_untwisted=Z2c_untwisted,
        beta_1_report=e.beta_1_report,
    )
    updated_inputs = replace(inputs, order=2) if inputs.order < 2 else inputs
    solution = replace(first_order, inputs=updated_inputs, second_order=second_order)
    if not attach_diagnostics:
        return solution
    from nearax.diagnostics import mercier_diagnostics, singularity_diagnostics, total_field_jet

    return replace(
        solution,
        mercier=mercier_diagnostics(solution) if first_order.qi is None else None,
        field_jet=total_field_jet(solution),
        singularity=singularity_diagnostics(solution),
    )


def _solve_affine_B20_pair(
    solution: NearAxisSolution, *, residual_tolerance: float = 1e-11, condition_limit: float = 1e12
) -> tuple[jax.Array, jax.Array, Callable[[jax.Array], NearAxisSolution]]:
    """Solve ``B2c = 0, 1`` with one dense LU and reconstruct any ``B2c`` linearly."""

    e, X2s, X2c_zero = _prepare_quasisymmetric(solution)
    matrix = _matrix(e)
    B0_curvature = e.B0 * e.kappa

    def X2c_of(B2c):
        return X2c_zero + B2c / B0_curvature

    B2c_pair = (jnp.zeros_like(solution.inputs.B2c), jnp.ones_like(solution.inputs.B2c))
    rhs_pair = [_right_hand_side(e, X2s, X2c_of(B2c)) for B2c in B2c_pair]
    sol_pair, pair_report = implicit_dense_linear_solve(
        matrix,
        jnp.stack(rhs_pair, axis=-1),
        residual_tolerance=residual_tolerance,
        condition_limit=condition_limit,
    )
    condition_estimate = pair_report.condition_estimate
    nphi = solution.inputs.nphi
    intercept = e.B0 * (e.kappa * sol_pair[:nphi, 0] + e.T20)
    response = e.B0 * (e.kappa * sol_pair[:nphi, 1] + e.T20) - intercept

    def reconstruct(B2c: jax.Array) -> NearAxisSolution:
        sol_opt = sol_pair[:, 0] + B2c * (sol_pair[:, 1] - sol_pair[:, 0])
        X2c = X2c_of(B2c)
        rhs_opt = _right_hand_side(e, X2s, X2c)
        residual_norm = _infinity_norm(matrix @ sol_opt - rhs_opt)
        rhs_norm = _infinity_norm(rhs_opt)
        relative_residual_norm = residual_norm / jnp.maximum(
            rhs_norm, jnp.finfo(rhs_opt.dtype).tiny
        )
        finite = (
            jnp.all(jnp.isfinite(sol_opt))
            & jnp.isfinite(residual_norm)
            & jnp.isfinite(condition_estimate)
        )
        well_conditioned = finite & (condition_estimate <= condition_limit)
        converged = finite & _linear_columns_converged(
            matrix,
            sol_opt,
            rhs_opt,
            residual_norm,
            rhs_norm,
            residual_tolerance=residual_tolerance,
            well_conditioned=well_conditioned,
        )
        sol_opt = _gate_tangent(sol_opt, jax.lax.stop_gradient(converged))
        report = LinearSolveReport(
            residual_norm=residual_norm,
            relative_residual_norm=relative_residual_norm,
            condition_estimate=condition_estimate,
            condition_number=None,
            finite=finite,
            converged=converged,
            well_conditioned=well_conditioned,
        )
        first_order_opt = replace(
            solution,
            inputs=replace(solution.inputs, B2c=B2c),
            second_order=None,
            mercier=None,
            field_jet=None,
            singularity=None,
            third_order=None,
        )
        return _finalize_second_order(
            first_order_opt, e, X2s=X2s, X2c=X2c, u=sol_opt, linear_report=report
        )

    return intercept, response, reconstruct


def solve_second_order(
    first_order: NearAxisSolution, *, attach_diagnostics: bool = False
) -> NearAxisSolution:
    """Add the complete finite-pressure/current second-order solution.

    Supports both quasisymmetric solutions (prescribed ``B2c, B2s``) and
    quasi-isodynamic solutions (prescribed ``X2c_vals, X2s_vals``).
    With ``attach_diagnostics`` the Mercier (QS), field-jet and singular-radius
    diagnostics and the exact condition number of the linear system are
    computed and stored; otherwise diagnostics are computed on attribute access.
    """

    if first_order.qi is None:
        e, X2s, X2c_zero = _prepare_quasisymmetric(first_order)
        X2c = X2c_zero + first_order.inputs.B2c / (e.B0 * e.kappa)
    else:
        e = _prepare_second_order(first_order)
        X2s, X2c = _qi_X2_profiles(first_order)
    u, linear_report = implicit_dense_linear_solve(
        _matrix(e), _right_hand_side(e, X2s, X2c), exact_condition_number=attach_diagnostics
    )
    return _finalize_second_order(
        first_order,
        e,
        X2s=X2s,
        X2c=X2c,
        u=u,
        linear_report=linear_report,
        attach_diagnostics=attach_diagnostics,
    )


def second_order_residuals(solution: NearAxisSolution) -> SecondOrderResiduals:
    """Evaluate all four r2 equations on the stored coefficients."""

    r2 = solution.second_order
    if r2 is None:
        raise ValueError("A second-order solution is required.")
    e = _prepare_second_order(solution)
    vars(e).update(
        Z20=r2.Z20, Z2s=r2.Z2s, Z2c=r2.Z2c, beta_0=r2.beta_0, beta_1c=r2.beta_1c, beta_1s=r2.beta_1s
    )
    fields, X2 = (r2.X20, r2.Y20, r2.Y2s, r2.Y2c), (r2.X2s, r2.X2c)
    return SecondOrderResiduals(
        *_force_balance(e, fields, *X2), *_area_constraints(e, *fields, *X2)
    )
