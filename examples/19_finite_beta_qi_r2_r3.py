"""Second-order quasi-isodynamic fields at finite pressure from spline profiles.

Finite-pressure companion of example 18. The pressure is ``p2 (r^2 - a^2)`` with p2 in Pa/m^2.
Only the first case fits X2 to the second-order QI condition, approximately, and only that case
differs from example 18 by pressure alone.
Command line: ``nearax examples/19_finite_beta_qi_r2_r3.toml --pretty``.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

import nearax as nax
from nearax.plotting import plot_b_contours

jax.config.update("jax_enable_x64", True)

RADIUS = 0.0125
VMEC_INPUT = Path("examples/output/input.qi_nfp1_beta_spline_r3")
FIGURE = Path("examples/output/19_finite_beta_qi_r2_r3.png")
CASES = {
    "nfp1 24 knots": dict(
        rc=(1.0, 0.0, -0.37537291, 0.0, 0.06404308, 0.0, -0.00572616),
        zs=(0.0, 0.0, -0.25548563, 0.0, 0.05035951, 0.0, -0.00445664),
        B0_spline=(1.16, 1.113137, 1.0, 0.886863, 0.84),
        d_over_curvature_spline=(0.594653, 0.5609, 0.580037, 0.580613, 0.579437),
        omn_method="non-zone-fourier",
        inflection_modes=(6, 1),
        qi_X2_knots=24,
        p2=-2.5e5,
        nphi=101,
    ),
    "nfp2 spline": dict(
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
    "nfp4 spline": dict(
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
}

print("case               iota  r_sing  B2c deviation  max beta0  max beta1  r2 residual")
solutions = {}
for name, case in CASES.items():
    solutions[name] = solution = nax.Qic(**case, order="r3")
    print(
        f"{name:<14} {float(solution.iota):+.5f}  {float(solution.r_singularity):.4f}  "
        f"{float(nax.qi_second_order_diagnostics(solution).B2c_qi_deviation_max):13.4f}  "
        f"{float(jnp.abs(solution.beta_0).max()):9.3f}  "
        f"{float(jnp.hypot(solution.beta_1c, solution.beta_1s).max()):9.3f}  "
        f"{float(nax.second_order_residuals(solution).maximum_absolute):11.1e}"
    )

shaped = solutions["nfp1 24 knots"]
export = nax.to_vmec(shaped, VMEC_INPUT, r=RADIUS, ntheta=36, mpol=8, ntor=24, ntor_max=24)
print("VMEC input:", export.path)
print("pressure on axis [Pa]:", export.pressure_axis)

figure, axes = plt.subplots(1, 3, figsize=(13.0, 3.8))
for ax, (name, solution) in zip(axes, solutions.items(), strict=True):
    plot_b_contours(solution, radius=RADIUS, ax=ax)
    ax.set_title(name)
figure.savefig(FIGURE, dpi=180, bbox_inches="tight")
print("saved:", FIGURE)
