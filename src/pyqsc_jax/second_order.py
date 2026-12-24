"""Complete second-order quasisymmetric near-axis coefficient solve."""

from collections.abc import Callable
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp

from pyqsc_jax.models import LinearSolveReport, NearAxisSolution, SecondOrderData
from pyqsc_jax.solvers import _gate_tangent, _infinity_norm, implicit_dense_linear_solve
from pyqsc_jax.spectral import _untwist

MU0 = 4e-7 * jnp.pi


def _safe_sqrt(value: jax.Array) -> jax.Array:
    """Square root with finite zero derivative at ``value == 0``."""

    is_zero = value == 0
    return jnp.where(is_zero, 0.0, jnp.sqrt(jnp.where(is_zero, 1.0, value)))


@dataclass(frozen=True)
class _SecondOrderSystem:
    """B2c-independent second-order operator and auxiliary coefficients."""

    V1: jax.Array
    V2: jax.Array
    V3: jax.Array
    Z20: jax.Array
    Z2s: jax.Array
    Z2c: jax.Array
    X2s: jax.Array
    X2c_zero: jax.Array
    beta_1s: jax.Array
    B20_base: jax.Array
    Y2s_from_X20: jax.Array
    Y2c_from_X20: jax.Array
    matrix: jax.Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class SecondOrderResiduals:
    """Independent residuals of the four coupled second-order equations."""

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


def _prepare_second_order_system(first_order: NearAxisSolution) -> _SecondOrderSystem:
    """Assemble the B2c-independent second-order matrix and coefficients."""

    inputs = first_order.inputs
    geometry = first_order.geometry
    D = geometry.d_d_varphi
    B0_over_abs_G0 = 1 / geometry.abs_G0_over_B0
    lp = geometry.abs_G0_over_B0
    X1c = first_order.X1c
    Y1s = first_order.Y1s
    Y1c = first_order.Y1c
    curvature = first_order.curvature
    torsion = first_order.torsion
    iotaN = first_order.iotaN
    sign_product = inputs.sG * inputs.spsi
    current_factor = inputs.spsi * inputs.I2 / inputs.B0

    V1 = X1c**2 + Y1c**2 + Y1s**2
    V2 = 2 * Y1s * Y1c
    V3 = X1c**2 + Y1c**2 - Y1s**2
    factor = -B0_over_abs_G0 / 8
    Z20 = factor * (D @ V1)
    Z2s = factor * (D @ V2 - 2 * iotaN * V3)
    Z2c = factor * (D @ V3 + 2 * iotaN * V2)

    qs = -iotaN * X1c - Y1s * torsion * lp
    qc = D @ X1c - Y1c * torsion * lp
    rs = D @ Y1s - iotaN * Y1c
    rc = D @ Y1c + iotaN * Y1s + X1c * torsion * lp
    X2s = (
        B0_over_abs_G0
        * (
            D @ Z2s
            - 2 * iotaN * Z2c
            + B0_over_abs_G0 * (lp**2 * inputs.B2s / inputs.B0 + (qc * qs + rc * rs) / 2)
        )
        / curvature
    )
    X2c_zero = (
        B0_over_abs_G0
        * (
            D @ Z2c
            + 2 * iotaN * Z2s
            - B0_over_abs_G0 * (lp**2 * inputs.etabar**2 / 2 - (qc**2 - qs**2 + rc**2 - rs**2) / 4)
        )
        / curvature
    )
    beta_1s = -4 * sign_product * MU0 * inputs.p2 * inputs.etabar * lp / (iotaN * inputs.B0**2)
    B20_base = inputs.B0 * (
        -B0_over_abs_G0 * (D @ Z20)
        + inputs.etabar**2 / 2
        - MU0 * inputs.p2 / inputs.B0**2
        - B0_over_abs_G0**2 * (qc**2 + qs**2 + rc**2 + rs**2) / 4
    )

    Y2s_from_X20 = -sign_product * curvature**2 / inputs.etabar**2
    Y2c_from_X20 = -sign_product * curvature**2 * first_order.sigma / inputs.etabar**2

    fX0_from_X20 = -4 * sign_product * lp * (Y2c_from_X20 * Z2s - Y2s_from_X20 * Z2c)
    fXs_from_X20 = (
        -torsion * lp * Y2s_from_X20
        - 4 * sign_product * lp * Y2c_from_X20 * Z20
        + 2 * current_factor * lp * Y2s_from_X20
    )
    fXs_from_Y20 = -4 * sign_product * lp * (-Z2c + Z20)
    fXc_from_X20 = (
        -torsion * lp * Y2c_from_X20
        + 4 * sign_product * lp * Y2s_from_X20 * Z20
        + 2 * current_factor * lp * Y2c_from_X20
    )
    fY0_from_X20 = torsion * lp - 2 * current_factor * lp
    fYs_from_X20 = -2 * iotaN * Y2c_from_X20 - 4 * sign_product * lp * Z2c
    fYc_from_X20 = 2 * iotaN * Y2s_from_X20 + 4 * sign_product * lp * Z2s

    block_00 = (
        Y1c[:, None] * D * Y2s_from_X20[None, :]
        - Y1s[:, None] * D * Y2c_from_X20[None, :]
        + jnp.diag(
            X1c * fXs_from_X20 - Y1s * fY0_from_X20 + Y1c * fYs_from_X20 - Y1s * fYc_from_X20
        )
    )
    block_01 = -2 * Y1s[:, None] * D + jnp.diag(X1c * fXs_from_Y20 - 2 * iotaN * Y1c)
    block_10 = (
        -X1c[:, None] * D
        + Y1s[:, None] * D * Y2s_from_X20[None, :]
        + Y1c[:, None] * D * Y2c_from_X20[None, :]
        + jnp.diag(
            -X1c * fX0_from_X20
            + X1c * fXc_from_X20
            - Y1c * fY0_from_X20
            + Y1s * fYs_from_X20
            + Y1c * fYc_from_X20
        )
    )
    # In block_11, fX0_from_Y20 == fXc_from_Y20 and fY0_from_Y20 == fYc_from_Y20 == 0,
    # leaving diag(-2 * iotaN * Y1s).
    block_11 = jnp.diag(-2 * iotaN * Y1s)
    matrix = jnp.concatenate(
        (
            jnp.concatenate((block_00, block_01), axis=1),
            jnp.concatenate((block_10, block_11), axis=1),
        ),
        axis=0,
    )

    return _SecondOrderSystem(
        V1=V1,
        V2=V2,
        V3=V3,
        Z20=Z20,
        Z2s=Z2s,
        Z2c=Z2c,
        X2s=X2s,
        X2c_zero=X2c_zero,
        beta_1s=beta_1s,
        B20_base=B20_base,
        Y2s_from_X20=Y2s_from_X20,
        Y2c_from_X20=Y2c_from_X20,
        matrix=matrix,
    )


def _assemble_periodic_rhs(
    first_order: NearAxisSolution, system: _SecondOrderSystem, B2c: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Assemble the B2c-dependent inhomogeneous terms and full right-hand side."""

    inputs = first_order.inputs
    geometry = first_order.geometry
    D = geometry.d_d_varphi
    lp = geometry.abs_G0_over_B0
    X1c = first_order.X1c
    Y1s = first_order.Y1s
    Y1c = first_order.Y1c
    curvature = first_order.curvature
    torsion = first_order.torsion
    iotaN = first_order.iotaN
    sign_product = inputs.sG * inputs.spsi
    current_factor = inputs.spsi * inputs.I2 / inputs.B0
    X2s = system.X2s
    Z20, Z2s, Z2c = system.Z20, system.Z2s, system.Z2c
    beta_1s = system.beta_1s

    X2c = system.X2c_zero + B2c / (inputs.B0 * curvature)
    Y2s_inhomogeneous = sign_product * (
        -curvature / 2 + curvature**2 / inputs.etabar**2 * (-X2c + X2s * first_order.sigma)
    )
    Y2c_inhomogeneous = (
        sign_product * curvature**2 / inputs.etabar**2 * (X2s + X2c * first_order.sigma)
    )

    fX0_inhomogeneous = (
        curvature * lp * Z20
        - 4 * sign_product * lp * (Y2c_inhomogeneous * Z2s - Y2s_inhomogeneous * Z2c)
        - current_factor * (curvature * sign_product / 2) * lp
        + beta_1s * lp * Y1c / 2
    )
    fXs_inhomogeneous = (
        D @ X2s
        - 2 * iotaN * X2c
        - torsion * lp * Y2s_inhomogeneous
        + curvature * lp * Z2s
        - 4 * sign_product * lp * Y2c_inhomogeneous * Z20
        - current_factor * (curvature * sign_product / 2 - 2 * Y2s_inhomogeneous) * lp
        - lp * beta_1s * Y1s / 2
    )
    fXc_inhomogeneous = (
        D @ X2c
        + 2 * iotaN * X2s
        - torsion * lp * Y2c_inhomogeneous
        + curvature * lp * Z2c
        + 4 * sign_product * lp * Y2s_inhomogeneous * Z20
        - current_factor * (curvature * sign_product / 2 - 2 * Y2c_inhomogeneous) * lp
        - lp * beta_1s * Y1c / 2
    )
    fY0_inhomogeneous = (
        -4 * sign_product * lp * (X2s * Z2c - X2c * Z2s)
        + current_factor * curvature * X1c**2 * lp / 2
        - lp * beta_1s * X1c / 2
    )
    fYs_inhomogeneous = (
        D @ Y2s_inhomogeneous
        - 2 * iotaN * Y2c_inhomogeneous
        + torsion * lp * X2s
        + 4 * sign_product * lp * X2c * Z20
        - 2 * current_factor * X2s * lp
    )
    fYc_inhomogeneous = (
        D @ Y2c_inhomogeneous
        + 2 * iotaN * Y2s_inhomogeneous
        + torsion * lp * X2c
        - 4 * sign_product * lp * X2s * Z20
        - current_factor * (-curvature * X1c**2 / 2 + 2 * X2c) * lp
        + lp * beta_1s * X1c / 2
    )

    rhs_1 = -(
        X1c * fXs_inhomogeneous
        - Y1s * fY0_inhomogeneous
        + Y1c * fYs_inhomogeneous
        - Y1s * fYc_inhomogeneous
    )
    rhs_2 = -(
        -X1c * fX0_inhomogeneous
        + X1c * fXc_inhomogeneous
        - Y1c * fY0_inhomogeneous
        + Y1s * fYs_inhomogeneous
        + Y1c * fYc_inhomogeneous
    )
    return X2c, Y2s_inhomogeneous, Y2c_inhomogeneous, jnp.concatenate((rhs_1, rhs_2))


def _finalize_second_order(
    first_order: NearAxisSolution,
    system: _SecondOrderSystem,
    *,
    X2c: jax.Array,
    Y2s_inhomogeneous: jax.Array,
    Y2c_inhomogeneous: jax.Array,
    X20: jax.Array,
    Y20: jax.Array,
    linear_report: LinearSolveReport,
    attach_diagnostics: bool = False,
) -> NearAxisSolution:
    """Assemble ``SecondOrderData`` and optional diagnostics from solved ``X20``, ``Y20``."""

    inputs = first_order.inputs
    geometry = first_order.geometry
    D = geometry.d_d_varphi
    X1c = first_order.X1c
    Y1s = first_order.Y1s
    Y1c = first_order.Y1c
    curvature = first_order.curvature
    torsion = first_order.torsion

    Y2s = Y2s_inhomogeneous + system.Y2s_from_X20 * X20
    Y2c = Y2c_inhomogeneous + system.Y2c_from_X20 * X20 + Y20
    B20 = system.B20_base + inputs.B0 * curvature * X20

    weights = geometry.d_l_d_phi
    B20_mean = jnp.sum(B20 * weights) / jnp.sum(weights)
    B20_anomaly = B20 - B20_mean
    B20_residual = _safe_sqrt(jnp.sum(B20_anomaly**2 * weights) / jnp.sum(weights)) / inputs.B0
    B20_variation = jnp.max(B20) - jnp.min(B20)
    G2 = -MU0 * inputs.p2 * first_order.G0 / inputs.B0**2 - first_order.iota * inputs.I2
    N_helicity = -first_order.helicity * inputs.axis.nfp

    d_X1c_d_varphi = D @ X1c
    d_Y1c_d_varphi = D @ Y1c
    d_Y1s_d_varphi = D @ Y1s
    untwisting_angle = -first_order.helicity * inputs.axis.nfp * first_order.varphi
    phase = 2 * untwisting_angle
    X2s_untwisted, X2c_untwisted = _untwist(system.X2s, X2c, phase)
    Y2s_untwisted, Y2c_untwisted = _untwist(Y2s, Y2c, phase)
    Z2s_untwisted, Z2c_untwisted = _untwist(system.Z2s, system.Z2c, phase)
    second_order = SecondOrderData(
        linear_report=linear_report,
        V1=system.V1,
        V2=system.V2,
        V3=system.V3,
        X20=X20,
        X2s=system.X2s,
        X2c=X2c,
        Y20=Y20,
        Y2s=Y2s,
        Y2c=Y2c,
        Z20=system.Z20,
        Z2s=system.Z2s,
        Z2c=system.Z2c,
        beta_1s=system.beta_1s,
        B20=B20,
        B20_mean=B20_mean,
        B20_anomaly=B20_anomaly,
        B20_residual=B20_residual,
        B20_variation=B20_variation,
        G2=G2,
        N_helicity=N_helicity,
        d_curvature_d_varphi=D @ curvature,
        d_torsion_d_varphi=D @ torsion,
        d_X20_d_varphi=D @ X20,
        d_X2s_d_varphi=D @ system.X2s,
        d_X2c_d_varphi=D @ X2c,
        d_Y20_d_varphi=D @ Y20,
        d_Y2s_d_varphi=D @ Y2s,
        d_Y2c_d_varphi=D @ Y2c,
        d_Z20_d_varphi=D @ system.Z20,
        d_Z2s_d_varphi=D @ system.Z2s,
        d_Z2c_d_varphi=D @ system.Z2c,
        d2_X1c_d_varphi2=D @ d_X1c_d_varphi,
        d2_Y1c_d_varphi2=D @ d_Y1c_d_varphi,
        d2_Y1s_d_varphi2=D @ d_Y1s_d_varphi,
        X20_untwisted=X20,
        X2s_untwisted=X2s_untwisted,
        X2c_untwisted=X2c_untwisted,
        Y20_untwisted=Y20,
        Y2s_untwisted=Y2s_untwisted,
        Y2c_untwisted=Y2c_untwisted,
        Z20_untwisted=system.Z20,
        Z2s_untwisted=Z2s_untwisted,
        Z2c_untwisted=Z2c_untwisted,
    )
    solution = replace(first_order, second_order=second_order)
    if not attach_diagnostics:
        return solution
    from pyqsc_jax.diagnostics import mercier_diagnostics, singularity_diagnostics, total_field_jet

    return replace(
        solution,
        mercier=mercier_diagnostics(solution),
        field_jet=total_field_jet(solution),
        singularity=singularity_diagnostics(solution),
    )


def _solve_affine_B20_pair(
    solution: NearAxisSolution, *, residual_tolerance: float = 1e-11, condition_limit: float = 1e12
) -> tuple[jax.Array, jax.Array, Callable[[jax.Array], NearAxisSolution]]:
    """Solve ``B2c = 0, 1`` with one dense LU and reconstruct any ``B2c`` linearly."""

    system = _prepare_second_order_system(solution)
    zero = jnp.zeros_like(solution.inputs.B2c)
    one = jnp.ones_like(solution.inputs.B2c)
    _, _, _, rhs_zero = _assemble_periodic_rhs(solution, system, zero)
    _, _, _, rhs_one = _assemble_periodic_rhs(solution, system, one)
    rhs_pair = jnp.stack((rhs_zero, rhs_one), axis=-1)
    sol_pair, pair_report = implicit_dense_linear_solve(
        system.matrix,
        rhs_pair,
        residual_tolerance=residual_tolerance,
        condition_limit=condition_limit,
    )
    condition_estimate = pair_report.condition_estimate
    nphi = solution.inputs.nphi
    B0_curvature = solution.inputs.B0 * solution.curvature
    intercept = system.B20_base + B0_curvature * sol_pair[:nphi, 0]
    response = (system.B20_base + B0_curvature * sol_pair[:nphi, 1]) - intercept

    def reconstruct(B2c: jax.Array) -> NearAxisSolution:
        sol_opt = sol_pair[:, 0] + B2c * (sol_pair[:, 1] - sol_pair[:, 0])
        X2c_opt, Y2s_inhom_opt, Y2c_inhom_opt, rhs_opt = _assemble_periodic_rhs(
            solution, system, B2c
        )
        residual_norm = _infinity_norm(system.matrix @ sol_opt - rhs_opt)
        rhs_norm = _infinity_norm(rhs_opt)
        relative_residual_norm = residual_norm / jnp.maximum(
            rhs_norm, jnp.finfo(rhs_opt.dtype).tiny
        )
        finite = (
            jnp.all(jnp.isfinite(sol_opt))
            & jnp.isfinite(residual_norm)
            & jnp.isfinite(condition_estimate)
        )
        converged = finite & (relative_residual_norm <= residual_tolerance)
        well_conditioned = finite & (condition_estimate <= condition_limit)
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
        X20_opt, Y20_opt = jnp.split(sol_opt, 2)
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
            first_order_opt,
            system,
            X2c=X2c_opt,
            Y2s_inhomogeneous=Y2s_inhom_opt,
            Y2c_inhomogeneous=Y2c_inhom_opt,
            X20=X20_opt,
            Y20=Y20_opt,
            linear_report=report,
            attach_diagnostics=False,
        )

    return intercept, response, reconstruct


def solve_second_order(
    first_order: NearAxisSolution, *, attach_diagnostics: bool = False
) -> NearAxisSolution:
    """Add the complete finite-pressure/current second-order solution.

    With ``attach_diagnostics`` the Mercier, field-jet and singular-radius
    diagnostics and the exact condition number of the linear system are
    computed and stored; otherwise diagnostics are computed on attribute access.
    """

    system = _prepare_second_order_system(first_order)
    X2c, Y2s_inhomogeneous, Y2c_inhomogeneous, right_hand_side = _assemble_periodic_rhs(
        first_order, system, first_order.inputs.B2c
    )
    solution, linear_report = implicit_dense_linear_solve(
        system.matrix, right_hand_side, exact_condition_number=attach_diagnostics
    )
    X20, Y20 = jnp.split(solution, 2)
    return _finalize_second_order(
        first_order,
        system,
        X2c=X2c,
        Y2s_inhomogeneous=Y2s_inhomogeneous,
        Y2c_inhomogeneous=Y2c_inhomogeneous,
        X20=X20,
        Y20=Y20,
        linear_report=linear_report,
        attach_diagnostics=attach_diagnostics,
    )


def second_order_residuals(solution: NearAxisSolution) -> SecondOrderResiduals:
    """Evaluate all four r2 equations independently of matrix assembly."""

    r2 = solution.second_order
    if r2 is None:
        raise ValueError("A second-order solution is required.")
    inputs = solution.inputs
    D = solution.geometry.d_d_varphi
    lp = solution.geometry.abs_G0_over_B0
    sign_product = inputs.sG * inputs.spsi
    current_factor = inputs.spsi * inputs.I2 / inputs.B0

    fX0 = (
        D @ r2.X20
        - solution.torsion * lp * r2.Y20
        + solution.curvature * lp * r2.Z20
        - 4 * sign_product * lp * (r2.Y2c * r2.Z2s - r2.Y2s * r2.Z2c)
        - current_factor * (solution.curvature * solution.X1c * solution.Y1c / 2 - 2 * r2.Y20) * lp
        + lp * r2.beta_1s * solution.Y1c / 2
    )
    fXs = (
        D @ r2.X2s
        - 2 * solution.iotaN * r2.X2c
        - solution.torsion * lp * r2.Y2s
        + solution.curvature * lp * r2.Z2s
        - 4 * sign_product * lp * (-r2.Y20 * r2.Z2c + r2.Y2c * r2.Z20)
        - current_factor * (solution.curvature * solution.X1c * solution.Y1s / 2 - 2 * r2.Y2s) * lp
        - lp * r2.beta_1s * solution.Y1s / 2
    )
    fXc = (
        D @ r2.X2c
        + 2 * solution.iotaN * r2.X2s
        - solution.torsion * lp * r2.Y2c
        + solution.curvature * lp * r2.Z2c
        - 4 * sign_product * lp * (r2.Y20 * r2.Z2s - r2.Y2s * r2.Z20)
        - current_factor * (solution.curvature * solution.X1c * solution.Y1c / 2 - 2 * r2.Y2c) * lp
        - lp * r2.beta_1s * solution.Y1c / 2
    )
    fY0 = (
        D @ r2.Y20
        + solution.torsion * lp * r2.X20
        - 4 * sign_product * lp * (r2.X2s * r2.Z2c - r2.X2c * r2.Z2s)
        - current_factor * (-solution.curvature * solution.X1c**2 / 2 + 2 * r2.X20) * lp
        - lp * r2.beta_1s * solution.X1c / 2
    )
    fYs = (
        D @ r2.Y2s
        - 2 * solution.iotaN * r2.Y2c
        + solution.torsion * lp * r2.X2s
        - 4 * sign_product * lp * (r2.X20 * r2.Z2c - r2.X2c * r2.Z20)
        - 2 * current_factor * r2.X2s * lp
    )
    fYc = (
        D @ r2.Y2c
        + 2 * solution.iotaN * r2.Y2s
        + solution.torsion * lp * r2.X2c
        - 4 * sign_product * lp * (r2.X2s * r2.Z20 - r2.X20 * r2.Z2s)
        - current_factor * (-solution.curvature * solution.X1c**2 / 2 + 2 * r2.X2c) * lp
        + lp * r2.beta_1s * solution.X1c / 2
    )
    force_balance_1 = (
        solution.X1c * fXs - solution.Y1s * fY0 + solution.Y1c * fYs - solution.Y1s * fYc
    )
    force_balance_2 = (
        -solution.X1c * fX0
        + solution.X1c * fXc
        - solution.Y1c * fY0
        + solution.Y1s * fYs
        + solution.Y1c * fYc
    )
    area_constraint_1 = (
        -solution.X1c * r2.Y2c
        + solution.X1c * r2.Y20
        + r2.X2s * solution.Y1s
        + r2.X2c * solution.Y1c
        - r2.X20 * solution.Y1c
    )
    area_constraint_2 = (
        solution.X1c * r2.Y2s
        + r2.X2c * solution.Y1s
        - r2.X2s * solution.Y1c
        + r2.X20 * solution.Y1s
        + sign_product * solution.X1c * solution.curvature / 2
    )
    return SecondOrderResiduals(
        force_balance_1=force_balance_1,
        force_balance_2=force_balance_2,
        area_constraint_1=area_constraint_1,
        area_constraint_2=area_constraint_2,
    )
