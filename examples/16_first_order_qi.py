"""Construct a first-order quasi-isodynamic field and plot |B| in Boozer angles."""

from pathlib import Path

import numpy as np

import nearax as nax
from nearax.plotting import plot_b_contours

DELTA = 0.2 * np.pi  # width of the buffers next to the field maximum
RADIUS = 0.02
VMEC_RADIUS = 0.05
VMEC_CONTROLS = {"ns_array": (16,), "ftol_array": (1e-16,), "niter_array": (30000,)}
VMEC_INPUT = Path("examples/output/input.qi")
FIGURE = Path("examples/output/16_first_order_qi.png")

solution = nax.Qic(
    rc=[1.0, 0.0, -0.2],
    zs=[0.0, 0.0, 0.35],
    B0_vals=[1.0, 0.1],
    d_svals=[0.0, 1.08, 0.26, 0.46],
    omn_method="buffer",
    delta=DELTA,
    nphi=151,
)
print("iota:", float(solution.iota))
print("sigma residual:", float(solution.root_report.residual_norm))
print("maximum elongation:", float(solution.elongation.max()))

export = nax.to_vmec(
    solution, VMEC_INPUT, r=VMEC_RADIUS, mpol=6, ntor=24, ntor_max=24, parameters=VMEC_CONTROLS
)
print("VMEC input:", export.path)
print("maximum R error [m]:", float(export.boundary.maximum_R_reconstruction_error))

figure, ax = plot_b_contours(solution, radius=RADIUS, levels=np.linspace(0.91, 1.09, 13))
for edge in (DELTA, 2 * np.pi - DELTA):
    ax.axvline(edge, color="k", linestyle=":")
figure.savefig(FIGURE, dpi=180, bbox_inches="tight")
print("saved:", FIGURE)
