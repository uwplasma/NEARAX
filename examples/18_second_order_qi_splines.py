"""Second-order quasi-isodynamic fields in vacuum from spline profiles.

``qi_X2_knots`` lets ``Qic`` fit the second-order shaping X2 to the second-order QI condition. The
field is then approximately quasi-isodynamic, with the printed B2c deviation as residual. The
nfp = 2 and 3 cases prescribe X2 independently of that condition.
Command line: ``nearax examples/18_second_order_qi_splines.toml --pretty``.
"""

from pathlib import Path

import jax
import matplotlib.pyplot as plt

import nearax as nax
from nearax.plotting import plot_b_contours

jax.config.update("jax_enable_x64", True)

RADIUS = 0.0125
VMEC_INPUT = Path("examples/output/input.qi_nfp1_vac_spline_r3")
FIGURE = Path("examples/output/18_second_order_qi_splines.png")
NFP1 = dict(
    rc=(1.0, 0.0, -0.37537291, 0.0, 0.06404308, 0.0, -0.00572616),
    zs=(0.0, 0.0, -0.25548563, 0.0, 0.05035951, 0.0, -0.00445664),
    B0_spline=(1.16, 1.113137, 1.0, 0.886863, 0.84),
    d_over_curvature_spline=(0.594653, 0.5609, 0.580037, 0.580613, 0.579437),
    omn_method="non-zone-fourier",
    inflection_modes=(6, 1),
    nphi=101,
)
CASES = {
    "nfp1 X2 = 0": NFP1,
    "nfp1 8 knots": NFP1 | dict(qi_X2_knots=8),
    "nfp1 16 knots": NFP1 | dict(qi_X2_knots=16),
    "nfp1 24 knots": NFP1 | dict(qi_X2_knots=24),
    "nfp2 Fourier": dict(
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
        nphi=101,
    ),
    "nfp3 spline": dict(
        rc=(1.0, 0.0, -0.03839283, 0.0, 0.00319000, 0.0, -0.00012928),
        zs=(0.0, 0.0, -0.03270528, 0.0, 0.00387964, 0.0, -0.00006977),
        nfp=3,
        B0_vals=(1.0, 0.16),
        d_over_curvature_spline=(0.50, 0.62, 0.72, 0.62, 0.50),
        omn_method="non-zone-fourier",
        inflection_modes=(6, 1),
        X2c_spline=(0.20, 0.40, 0.25, 0.10),
        X2s_spline=(0.10, 0.0, -0.12, -0.05, -0.10),
        nphi=121,
    ),
}

print("case               iota  r_sing  B2c deviation  r2 residual  flux residual")
solutions = {}
for name, case in CASES.items():
    solutions[name] = solution = nax.Qic(**case, order="r3")
    print(
        f"{name:<14} {float(solution.iota):+.5f}  {float(solution.r_singularity):.4f}  "
        f"{float(nax.qi_second_order_diagnostics(solution).B2c_qi_deviation_max):13.4f}  "
        f"{float(nax.second_order_residuals(solution).maximum_absolute):11.1e}  "
        f"{float(solution.third_order.flux_constraint_residual):13.1e}"
    )

shaped = solutions["nfp1 24 knots"]
export = nax.to_vmec(shaped, VMEC_INPUT, r=RADIUS, ntheta=36, mpol=8, ntor=24, ntor_max=24)
print("VMEC input:", export.path)
print("maximum R error [m]:", float(export.boundary.maximum_R_reconstruction_error))

figure, axes = plt.subplots(1, 3, figsize=(13.0, 3.8))
for ax, name in zip(axes, ("nfp1 24 knots", "nfp2 Fourier", "nfp3 spline"), strict=True):
    plot_b_contours(solutions[name], radius=RADIUS, ax=ax)
    ax.set_title(name)
figure.savefig(FIGURE, dpi=180, bbox_inches="tight")
print("saved:", FIGURE)
