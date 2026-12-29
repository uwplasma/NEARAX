"""Finite-pressure second- and third-order quasi-isodynamic configurations with splines.

Solves finite-beta QI equilibria at order r2 and r3 across nfp = 1, 2, and 4 with
nonzero beta_0, beta_1c, and beta_1s, and exports a finite-beta r3 VMEC input.
Pair with ``nearax examples/19_finite_beta_qi_r2_r3.toml``.
"""

from pathlib import Path

import jax
import jax.numpy as jnp

import nearax as nax

jax.config.update("jax_enable_x64", True)

VMEC_OUTPUT = Path("examples/output/input.qi_nfp2_beta_spline_r3")
VMEC_RADIUS = 0.025

CASES = [
    (
        "nfp1_beta_spline",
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
            p2=-2.5e5,
            nphi=101,
        ),
    ),
    (
        "nfp2_beta_spline",
        dict(
            rc=(1.0, 0.0, -0.08919001, 0.0, 0.00907321, 0.0, -0.00050709),
            zs=(0.0, 0.0, -0.07985551, 0.0, 0.01101335, 0.0, -0.00031790),
            nfp=2,
            B0_vals=(1.0, 0.16),
            d_over_curvature_spline=(0.46, 0.56, 0.64, 0.56, 0.46),
            omn_method="simple-fourier",
            k_buffer=2,
            inflection_modes=(6, 1),
            X2c_spline=(0.18, 0.32, 0.24, 0.10),
            X2s_spline=(0.15, 0.05, -0.10, -0.05, -0.15),
            p2=-1.5e6,
            nphi=121,
        ),
    ),
    (
        "nfp4_beta_spline",
        dict(
            rc=(1.0, 0.0, -0.021, 0.0, 0.0014, 0.0, -0.00004),
            zs=(0.0, 0.0, -0.018, 0.0, 0.0018, 0.0, -0.00002),
            nfp=4,
            B0_spline=(1.15, 1.106, 1.0, 0.894, 0.85),
            d_over_curvature_spline=(0.52, 0.62, 0.70, 0.62, 0.52),
            omn_method="simple-fourier",
            k_buffer=2,
            inflection_modes=(6, 1),
            X2c_spline=(0.15, 0.30, 0.20, 0.08),
            X2s_spline=(0.08, 0.0, -0.08, -0.04, -0.08),
            p2=-2.0e6,
            nphi=121,
        ),
    ),
]

print("Solving finite-beta spline QI configurations at order r2 and r3...")
for name, kwargs in CASES:
    sol_r2 = nax.Qic(**kwargs, order="r2")
    sol_r3 = nax.Qic(**kwargs, order="r3")
    r2_res = float(nax.second_order_residuals(sol_r2).maximum_absolute)
    max_b0 = float(jnp.max(jnp.abs(sol_r3.beta_0)))
    max_b1 = float(jnp.max(jnp.hypot(sol_r3.beta_1c, sol_r3.beta_1s)))
    print(
        f"  {name:<18} p2={kwargs['p2']:+.1e} iota={float(sol_r3.iota):+.5f} "
        f"r_sing={float(sol_r3.r_singularity):.4f} max|beta0|={max_b0:.3f} "
        f"max|beta1|={max_b1:.3f} r2_res={r2_res:.1e} "
        f"flux_res={float(sol_r3.third_order.flux_constraint_residual):.1e}"
    )

sol_nfp2 = nax.Qic(**CASES[1][1], order="r3")
export = nax.to_vmec(sol_nfp2, VMEC_OUTPUT, r=VMEC_RADIUS, ntheta=36, mpol=8, ntor=24, ntor_max=24)
print("Exported finite-beta VMEC boundary:", export.path)
print("On-axis pressure AM[0] [Pa]:", export.pressure_axis)
