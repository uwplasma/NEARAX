"""Vacuum second-order QI spline shaping and r2/r3 comparison.

Demonstrates periodic degree-7 spline profiles (B0_spline, d_over_curvature_spline,
X2c_spline, X2s_spline), analytical second-order QI shaping via evaluate_qi_X2 and
project_qi_X2_splines on an nfp = 1 axis with near-zero turning-point residual,
VMEC export at order r3, and prescribed-X2 comparisons at nfp = 2 and 3.
Pair with ``nearax examples/18_second_order_qi_splines.toml``.
"""

from pathlib import Path

import jax
import jax.numpy as jnp

import nearax as nax

jax.config.update("jax_enable_x64", True)

NPHI = 101
VMEC_OUTPUT = Path("examples/output/input.qi_nfp1_vac_spline_r3")
VMEC_RADIUS = 0.0125

NFP1_BASE = dict(
    rc=(1.0, 0.0, -0.37537291, 0.0, 0.06404308, 0.0, -0.00572616),
    zs=(0.0, 0.0, -0.25548563, 0.0, 0.05035951, 0.0, -0.00445664),
    nfp=1,
    B0_spline=(1.16, 1.113137, 1.0, 0.886863, 0.84),
    d_over_curvature_spline=(0.594653, 0.5609, 0.580037, 0.580613, 0.579437),
    omn_method="non-zone-fourier",
    k_buffer=1,
    inflection_modes=(6, 1),
    nphi=NPHI,
)

# 1. Second-order QI shaping on the nfp = 1 axis via evaluate_qi_X2 and project_qi_X2_splines.
sol_r1 = nax.Qic(**NFP1_BASE, order="r1")
tp_vals, tp_res = nax.qi_turning_point_consistency(sol_r1)
X2c_analytic, X2s_analytic = nax.evaluate_qi_X2(sol_r1)
unshaped_r2 = nax.Qic(**NFP1_BASE, order="r2")
qd_unshaped = nax.qi_second_order_diagnostics(unshaped_r2)

print("Second-order QI shaping on nfp = 1 (vacuum, periodic degree-7 splines):")
print(
    f"  turning-point residual = {float(tp_res):.2e}, "
    f"max|X2c_analytic| = {float(jnp.max(jnp.abs(X2c_analytic))):.2f}"
)
print(
    f"  unshaped (X2 = 0)  B2c_qi_dev = {float(qd_unshaped.B2c_qi_deviation_max):.4f} "
    f"(target max = {float(jnp.max(jnp.abs(qd_unshaped.B2c_qi_target))):.4f})"
)

sol_shaped_r3 = None
for n_knots in (8, 16, 24):
    xc_sp, xs_sp = nax.project_qi_X2_splines(sol_r1, n_knots_c=n_knots, n_knots_s=n_knots + 1)
    sol_r2 = nax.Qic(**NFP1_BASE, X2c_spline=xc_sp, X2s_spline=xs_sp, order="r2")
    sol_r3 = nax.Qic(**NFP1_BASE, X2c_spline=xc_sp, X2s_spline=xs_sp, order="r3")
    qd = nax.qi_second_order_diagnostics(sol_r3)
    r2_res = float(nax.second_order_residuals(sol_r2).maximum_absolute)
    print(
        f"  shaped ({n_knots:2d} knots)  iota={float(sol_r3.iota):+.5f} "
        f"B2c_qi_dev={float(qd.B2c_qi_deviation_max):.4f} "
        f"r_sing={float(sol_r3.r_singularity):.4f} r2_res={r2_res:.1e} "
        f"flux_res={float(sol_r3.third_order.flux_constraint_residual):.1e}"
    )
    sol_shaped_r3 = sol_r3

export = nax.to_vmec(
    sol_shaped_r3, VMEC_OUTPUT, r=VMEC_RADIUS, ntheta=36, mpol=8, ntor=24, ntor_max=24
)
print("Exported shaped nfp = 1 r3 VMEC boundary:", export.path)
print("Max R reconstruction error [m]:", float(export.boundary.maximum_R_reconstruction_error))

# 2. First-order QI configurations with prescribed second-order shaping X2 (not second-order QI).
PRESCRIBED_CASES = [
    (
        "nfp2_vac_fourier",
        dict(
            rc=(1.0, 0.0, -0.08919001, 0.0, 0.00907321, 0.0, -0.00050709),
            zs=(0.0, 0.0, -0.07985551, 0.0, 0.01101335, 0.0, -0.00031790),
            nfp=2,
            B0_vals=(1.0, 0.16),
            d_over_curvature=(0.58, -0.10, -0.04),
            omn_method="simple-fourier",
            k_buffer=2,
            inflection_modes=(6, 1),
            X2c_vals=(0.0, 0.30, 0.10),
            X2s_vals=(-0.10, 0.25, 0.05),
            nphi=NPHI,
        ),
    ),
    (
        "nfp3_vac_spline",
        dict(
            rc=(1.0, 0.0, -0.03839283, 0.0, 0.00319000, 0.0, -0.00012928),
            zs=(0.0, 0.0, -0.03270528, 0.0, 0.00387964, 0.0, -0.00006977),
            nfp=3,
            B0_vals=(1.0, 0.16),
            d_over_curvature_spline=(0.50, 0.62, 0.72, 0.62, 0.50),
            omn_method="non-zone-fourier",
            k_buffer=1,
            inflection_modes=(6, 1),
            X2c_spline=(0.20, 0.40, 0.25, 0.10),
            X2s_spline=(0.10, 0.0, -0.12, -0.05, -0.10),
            nphi=121,
        ),
    ),
]

print("\nFirst-order QI with prescribed second-order shaping X2 (order r2/r3):")
for name, kwargs in PRESCRIBED_CASES:
    sol_r2 = nax.Qic(**kwargs, order="r2")
    sol_r3 = nax.Qic(**kwargs, order="r3")
    r2_res = float(nax.second_order_residuals(sol_r2).maximum_absolute)
    qd = nax.qi_second_order_diagnostics(sol_r3)
    print(
        f"  {name:<18} iota={float(sol_r3.iota):+.5f} "
        f"r_sing={float(sol_r3.r_singularity):.4f} r2_res={r2_res:.1e} "
        f"flux_res={float(sol_r3.third_order.flux_constraint_residual):.1e} "
        f"B2c_qi_dev={float(qd.B2c_qi_deviation_max):.2f}"
    )
