"""Vacuum second- and third-order quasi-isodynamic configurations with periodic degree-7 splines.

Demonstrates full spline QI (B0_spline, d_over_curvature_spline, X2c_spline, X2s_spline),
analytical second-order QI shaping via evaluate_qi_X2 and project_qi_X2_splines, and VMEC
export across nfp = 1, 2, and 3. Pair with ``nearax examples/18_second_order_qi_splines.toml``.
"""

from pathlib import Path

import jax
import jax.numpy as jnp

import nearax as nax

jax.config.update("jax_enable_x64", True)

NPHI = 101
VMEC_OUTPUT = Path("examples/output/input.qi_nfp1_vac_spline_r3")
VMEC_RADIUS = 0.0125

CASES = [
    (
        "nfp1_vac_spline",
        dict(
            rc=(1.0, 0.0, -0.37537291, 0.0, 0.06404308, 0.0, -0.00572616),
            zs=(0.0, 0.0, -0.25548563, 0.0, 0.05035951, 0.0, -0.00445664),
            nfp=1,
            B0_spline=(1.16, 1.113137, 1.0, 0.886863, 0.84),
            d_over_curvature_spline=(0.594653, 0.5609, 0.580037, 0.580613, 0.579437),
            omn_method="non-zone-fourier",
            k_buffer=1,
            inflection_modes=(6, 1),
            X2c_spline=(
                2.531864,
                2.263564,
                0.56826,
                0.474783,
                0.418554,
                0.009073,
                -0.083857,
                -0.680857,
                0.517059,
                -1.455744,
            ),
            X2s_spline=(
                0.226411,
                -1.456218,
                -1.540196,
                -0.699002,
                -0.65676,
                -0.399643,
                0.145003,
                0.338669,
                0.043716,
                0.056297,
                0.271318,
            ),
            nphi=NPHI,
        ),
    ),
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

print("Solving vacuum QI configurations at order r2 and r3...")
for name, kwargs in CASES:
    sol_r2 = nax.Qic(**kwargs, order="r2")
    sol_r3 = nax.Qic(**kwargs, order="r3")
    r2_res = float(nax.second_order_residuals(sol_r2).maximum_absolute)
    qd = nax.qi_second_order_diagnostics(sol_r3)
    print(
        f"  {name:<18} iota={float(sol_r3.iota):+.5f} "
        f"max_elong={float(jnp.max(sol_r3.elongation)):.2f} "
        f"r_sing={float(sol_r3.r_singularity):.4f} r2_res={r2_res:.1e} "
        f"flux_res={float(sol_r3.third_order.flux_constraint_residual):.1e} "
        f"tp_res={float(qd.turning_point_residual):.1e}"
    )

# Export the nfp=1 full-spline r3 solution to a VMEC fixed-boundary input file.
sol_nfp1 = nax.Qic(**CASES[0][1], order="r3")
export = nax.to_vmec(sol_nfp1, VMEC_OUTPUT, r=VMEC_RADIUS, ntheta=36, mpol=8, ntor=24, ntor_max=24)
print("Exported VMEC boundary:", export.path)
print("Max R reconstruction error [m]:", float(export.boundary.maximum_R_reconstruction_error))
