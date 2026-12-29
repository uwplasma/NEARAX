"""Third-order flux-constraint corrections.

The concise relation is from Landreman & Sengupta (2019) and is cross-checked
against ``landreman/pyQSC:qsc/calculate_r3.py`` at the audited BSD-2-Clause
upstream commit recorded in the refactor baseline.
"""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp

from nearax.models import NearAxisSolution, ThirdOrderData
from nearax.second_order import MU0
from nearax.solvers import _largest
from nearax.spectral import _untwist


def _flux_constraint(solution: NearAxisSolution) -> jax.Array:
    """The flux-constraint coefficient from the parent O(r**3) equations.

    This is the primary route of ``landreman/pyQSC:qsc/calculate_r3.py``, transcribed from it
    verbatim. It shares no algebra with the two shortened forms that
    :func:`solve_third_order` compares it against, so their agreement tests the resolution
    of the second-order solution rather than repeating one expression.
    """

    r2, inputs, geometry = solution.second_order, solution.inputs, solution.geometry
    B0, G0, I2, iotaN = inputs.B0, solution.G0, inputs.I2, solution.iotaN
    B1c, B20 = inputs.etabar * B0, r2.B20
    X1c, Y1c, Y1s = solution.X1c, solution.Y1c, solution.Y1s
    X20, X2c, X2s, Y20, Y2c, Y2s = r2.X20, r2.X2c, r2.X2s, r2.Y20, r2.Y2c, r2.Y2s
    Z20, Z2c, Z2s = r2.Z20, r2.Z2c, r2.Z2s
    torsion, abs_G0_over_B0 = geometry.torsion, geometry.abs_G0_over_B0
    d_X1c_d_varphi = geometry.d_d_varphi @ X1c
    d_Y1c_d_varphi = geometry.d_d_varphi @ Y1c
    return (
        -4 * B0**2 * G0 * X20**2 * Y1c**2
        + 8 * B0**2 * G0 * X20 * X2c * Y1c**2
        - 4 * B0**2 * G0 * X2c**2 * Y1c**2
        - 4 * B0**2 * G0 * X2s**2 * Y1c**2
        + 8 * B0 * G0 * B1c * X1c * X2s * Y1c * Y1s
        + 16 * B0**2 * G0 * X20 * X2s * Y1c * Y1s
        + 2 * B0**2 * I2 * iotaN * X1c**2 * Y1s**2
        - G0 * B1c**2 * X1c**2 * Y1s**2
        - 4 * B0 * G0 * B20 * X1c**2 * Y1s**2
        - 8 * B0 * G0 * B1c * X1c * X20 * Y1s**2
        - 4 * B0**2 * G0 * X20**2 * Y1s**2
        - 8 * B0 * G0 * B1c * X1c * X2c * Y1s**2
        - 8 * B0**2 * G0 * X20 * X2c * Y1s**2
        - 4 * B0**2 * G0 * X2c**2 * Y1s**2
        - 4 * B0**2 * G0 * X2s**2 * Y1s**2
        + 8 * B0**2 * G0 * X1c * X20 * Y1c * Y20
        - 8 * B0**2 * G0 * X1c * X2c * Y1c * Y20
        - 8 * B0**2 * G0 * X1c * X2s * Y1s * Y20
        - 4 * B0**2 * G0 * X1c**2 * Y20**2
        - 8 * B0**2 * G0 * X1c * X20 * Y1c * Y2c
        + 8 * B0**2 * G0 * X1c * X2c * Y1c * Y2c
        + 24 * B0**2 * G0 * X1c * X2s * Y1s * Y2c
        + 8 * B0**2 * G0 * X1c**2 * Y20 * Y2c
        - 4 * B0**2 * G0 * X1c**2 * Y2c**2
        + 8 * B0**2 * G0 * X1c * X2s * Y1c * Y2s
        - 8 * B0 * G0 * B1c * X1c**2 * Y1s * Y2s
        - 8 * B0**2 * G0 * X1c * X20 * Y1s * Y2s
        - 24 * B0**2 * G0 * X1c * X2c * Y1s * Y2s
        - 4 * B0**2 * G0 * X1c**2 * Y2s**2
        - 4 * B0**2 * G0 * X1c**2 * Z20**2
        - 4 * B0**2 * G0 * Y1c**2 * Z20**2
        - 4 * B0**2 * G0 * Y1s**2 * Z20**2
        - 4 * B0**2 * abs_G0_over_B0 * I2 * Y1c * Y1s * Z2c
        + 8 * B0**2 * G0 * X1c**2 * Z20 * Z2c
        + 8 * B0**2 * G0 * Y1c**2 * Z20 * Z2c
        - 8 * B0**2 * G0 * Y1s**2 * Z20 * Z2c
        - 4 * B0**2 * G0 * X1c**2 * Z2c**2
        - 4 * B0**2 * G0 * Y1c**2 * Z2c**2
        - 4 * B0**2 * G0 * Y1s**2 * Z2c**2
        + 2 * B0**2 * abs_G0_over_B0 * I2 * X1c**2 * Z2s
        + 2 * B0**2 * abs_G0_over_B0 * I2 * Y1c**2 * Z2s
        - 2 * B0**2 * abs_G0_over_B0 * I2 * Y1s**2 * Z2s
        + 16 * B0**2 * G0 * Y1c * Y1s * Z20 * Z2s
        - 4 * B0**2 * G0 * X1c**2 * Z2s**2
        - 4 * B0**2 * G0 * Y1c**2 * Z2s**2
        - 4 * B0**2 * G0 * Y1s**2 * Z2s**2
        + B0**2 * abs_G0_over_B0 * I2 * X1c**3 * Y1s * torsion
        + B0**2 * abs_G0_over_B0 * I2 * X1c * Y1c**2 * Y1s * torsion
        + B0**2 * abs_G0_over_B0 * I2 * X1c * Y1s**3 * torsion
        - B0**2 * I2 * X1c * Y1c * Y1s * d_X1c_d_varphi
        + B0**2 * I2 * X1c**2 * Y1s * d_Y1c_d_varphi
    ) / (16 * B0**2 * G0 * X1c**2 * Y1s**2)


def _m1_product(
    ac: jax.Array, as_: jax.Array, b0: jax.Array, bc: jax.Array, bs: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """First-harmonic ``(cos, sin)`` part of ``(ac cos + as sin)(b0 + bc cos 2 + bs sin 2)``."""

    return (ac * (b0 + 0.5 * bc) + 0.5 * as_ * bs, as_ * (b0 - 0.5 * bc) + 0.5 * ac * bs)


def _flux_constraint_general(solution: NearAxisSolution) -> jax.Array:
    """Division-free parent O(r**3) Jacobian flux-constraint coefficient for varying B0 and X1s.

    Solves ``<J_2(C)>_theta = <(G + iota I) / B**2>_{theta, O(r**2)}`` directly in the signed
    Frenet frame, avoiding division by ``kappa``, ``X1c``, or ``Y1s`` (all of which vanish at
    points along a quasi-isodynamic axis).
    """

    r2, inputs, geometry = solution.second_order, solution.inputs, solution.geometry
    D = geometry.d_d_varphi
    lp = geometry.abs_G0_over_B0
    kappa, tau = geometry.curvature, geometry.torsion
    B0 = inputs.B0 if solution.qi is None else solution.qi.B0
    Bbar = inputs.spsi * inputs.B0
    G0 = solution.G0
    X1c, X1s, Y1c, Y1s = solution.X1c, solution.X1s, solution.Y1c, solution.Y1s
    X20, X2c, X2s = r2.X20, r2.X2c, r2.X2s
    Y20, Y2c, Y2s = r2.Y20, r2.Y2c, r2.Y2s
    Z20, Z2c, Z2s = r2.Z20, r2.Z2c, r2.Z2s
    zero = jnp.zeros_like(X1c)

    # First-harmonic projections of c1 = r1 x d_theta r2 + 2 r2 x d_theta r1.
    a_c, a_s = _m1_product(X1c, X1s, zero, 2 * Y2s, -2 * Y2c)
    b_c, b_s = _m1_product(Y1c, Y1s, zero, 2 * X2s, -2 * X2c)
    c_c, c_s = _m1_product(Y1s, -Y1c, X20, X2c, X2s)
    d_c, d_s = _m1_product(X1s, -X1c, Y20, Y2c, Y2s)
    c1t_c = a_c - b_c + 2 * (c_c - d_c)
    c1t_s = a_s - b_s + 2 * (c_s - d_s)

    e_c, e_s = _m1_product(Y1c, Y1s, zero, 2 * Z2s, -2 * Z2c)
    f_c, f_s = _m1_product(Y1s, -Y1c, Z20, Z2c, Z2s)
    c1n_c, c1n_s = e_c - 2 * f_c, e_s - 2 * f_s

    g_c, g_s = _m1_product(X1s, -X1c, Z20, Z2c, Z2s)
    h_c, h_s = _m1_product(X1c, X1s, zero, 2 * Z2s, -2 * Z2c)
    c1b_c, c1b_s = 2 * g_c - h_c, 2 * g_s - h_s

    # First-harmonic components of u1 = d_varphi r1 in (t, n, b).
    u1t_c, u1t_s = -lp * kappa * X1c, -lp * kappa * X1s
    u1n_c, u1n_s = D @ X1c - lp * tau * Y1c, D @ X1s - lp * tau * Y1s
    u1b_c, u1b_s = D @ Y1c + lp * tau * X1c, D @ Y1s + lp * tau * X1s

    c1_dot_u1 = 0.5 * (
        c1t_c * u1t_c
        + c1t_s * u1t_s
        + c1n_c * u1n_c
        + c1n_s * u1n_s
        + c1b_c * u1b_c
        + c1b_s * u1b_s
    )
    c0_t = X1c * Y1s - X1s * Y1c
    J2_zero = (
        c0_t * (r2.d_Z20_d_varphi - lp * kappa * X20) + 4 * lp * (X2c * Y2s - X2s * Y2c) + c1_dot_u1
    ) / Bbar

    B1c, B1s = B0 * kappa * X1c, B0 * kappa * X1s
    rhs_J2 = (G0 / B0**2) * (
        (r2.G2 + solution.iota * inputs.I2) / G0
        + 1.5 * (B1c**2 + B1s**2) / B0**2
        - 2.0 * r2.B20 / B0
    )
    return (rhs_J2 - J2_zero) / (4 * G0 / B0**2)


def solve_third_order(solution: NearAxisSolution) -> NearAxisSolution:
    """Add the r3 flux-constraint corrections required for consistency through second order.

    Supports both quasisymmetric (constant ``B0``) and quasi-isodynamic (varying ``B0(varphi)``
    and nonzero ``X1s(varphi)``) second-order solutions.
    """

    r2 = solution.second_order
    if r2 is None:
        raise ValueError("A second-order solution is required before the third-order correction.")
    inputs = solution.inputs
    geometry = solution.geometry
    length_scale = geometry.abs_G0_over_B0
    D = geometry.d_d_varphi
    B0 = inputs.B0 if solution.qi is None else solution.qi.B0
    Bbar = inputs.spsi * inputs.B0
    dvp = geometry.d_varphi_d_phi
    mean_inverse_B2 = 1 / B0**2 if solution.qi is None else jnp.sum(dvp / B0**2) / jnp.sum(dvp)
    d_X1c = D @ solution.X1c
    d_X1s = D @ solution.X1s
    d_Y1c = D @ solution.Y1c
    d_Y1s = D @ solution.Y1s
    first_order_norm = solution.X1c**2 + solution.X1s**2 + solution.Y1c**2 + solution.Y1s**2
    twist_term = (
        -length_scale * solution.torsion * first_order_norm
        + (solution.Y1c * d_X1c - solution.X1c * d_Y1c)
        + (solution.Y1s * d_X1s - solution.X1s * d_Y1s)
    )
    dB0_over_B0 = 0.0 if solution.qi is None else (D @ B0) / B0
    Q = (
        -Bbar
        * length_scale
        / (2 * solution.G0**2)
        * (solution.iotaN * inputs.I2 + MU0 * inputs.p2 * solution.G0 * mean_inverse_B2)
        + 2 * (r2.X2c * r2.Y2s - r2.X2s * r2.Y2c)
        + Bbar
        / (2 * solution.G0)
        * (length_scale * r2.X20 * solution.curvature - r2.d_Z20_d_varphi)
        + inputs.I2 / (4 * solution.G0) * twist_term
        + inputs.sG * Bbar**2 * r2.beta_0 / (4 * solution.G0 * B0) * dB0_over_B0
    )
    area_scale = inputs.sG * Bbar / B0
    coefficient = (
        _flux_constraint(solution) if solution.qi is None else _flux_constraint_general(solution)
    )
    N_helicity = solution.iota - solution.iotaN
    B0_correction = (
        -inputs.sG * B0**2 * (r2.G2 + inputs.I2 * N_helicity) * length_scale / (2 * solution.G0**2)
        - inputs.sG * B0**2 / Bbar * 2 * (r2.X2c * r2.Y2s - r2.X2s * r2.Y2c)
        - inputs.sG
        * B0**2
        / (2 * solution.G0)
        * (length_scale * r2.X20 * solution.curvature - r2.d_Z20_d_varphi)
        - inputs.sG * B0**2 / Bbar * inputs.I2 / (4 * solution.G0) * twist_term
        - Bbar * B0 * r2.beta_0 / (4 * solution.G0) * dB0_over_B0
    )

    zeros = jnp.zeros_like(solution.X1c)
    X3s1 = solution.X1s * coefficient
    X3c1 = solution.X1c * coefficient
    Y3s1 = solution.Y1s * coefficient
    Y3c1 = solution.Y1c * coefficient
    angle = -solution.helicity * inputs.axis.nfp * solution.varphi

    X3s1_untwisted, X3c1_untwisted = _untwist(X3s1, X3c1, angle)
    Y3s1_untwisted, Y3c1_untwisted = _untwist(Y3s1, Y3c1, angle)
    Z3s1_untwisted, Z3c1_untwisted = _untwist(zeros, zeros, angle)
    X3s3_untwisted, X3c3_untwisted = _untwist(zeros, zeros, 3 * angle)
    Y3s3_untwisted, Y3c3_untwisted = _untwist(zeros, zeros, 3 * angle)
    Z3s3_untwisted, Z3c3_untwisted = _untwist(zeros, zeros, 3 * angle)
    third_order = ThirdOrderData(
        flux_constraint_coefficient=coefficient,
        B0_order_a_squared_to_cancel=B0_correction,
        # The two checks pyQSC warns on: both vanish only as the second-order solve resolves.
        flux_constraint_residual=_largest(jnp.abs(coefficient + Q / (2 * area_scale))),
        consistency_error=_largest(jnp.abs(coefficient - B0_correction / (2 * B0))),
        X3s1=X3s1,
        X3c1=X3c1,
        Y3s1=Y3s1,
        Y3c1=Y3c1,
        Z3s1=zeros,
        Z3c1=zeros,
        X3s3=zeros,
        X3c3=zeros,
        Y3s3=zeros,
        Y3c3=zeros,
        Z3s3=zeros,
        Z3c3=zeros,
        d_X3c1_d_varphi=D @ X3c1,
        d_Y3s1_d_varphi=D @ Y3s1,
        d_Y3c1_d_varphi=D @ Y3c1,
        X3s1_untwisted=X3s1_untwisted,
        X3c1_untwisted=X3c1_untwisted,
        Y3s1_untwisted=Y3s1_untwisted,
        Y3c1_untwisted=Y3c1_untwisted,
        Z3s1_untwisted=Z3s1_untwisted,
        Z3c1_untwisted=Z3c1_untwisted,
        X3s3_untwisted=X3s3_untwisted,
        X3c3_untwisted=X3c3_untwisted,
        Y3s3_untwisted=Y3s3_untwisted,
        Y3c3_untwisted=Y3c3_untwisted,
        Z3s3_untwisted=Z3s3_untwisted,
        Z3c3_untwisted=Z3c3_untwisted,
    )
    updated_inputs = replace(inputs, order=3) if inputs.order != 3 else inputs
    return replace(solution, inputs=updated_inputs, third_order=third_order)
