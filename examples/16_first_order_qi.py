"""Construct a first-order quasi-isodynamic field and plot |B| in Boozer angles."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import nearax as nax
from nearax.plotting import plot_b_contours

RC = [1.0, 0.0, -0.2]
ZS = [0.0, 0.0, 0.35]
B0 = [1.0, 0.1]
D_SIN = [0.0, 1.08, 0.26, 0.46]
DELTA = 0.2 * np.pi
NPHI = 151
RADIUS = 0.02
NTHETA = 64
VMEC_RADIUS = 0.05
VMEC_FTOL = 1e-16  # looser force tolerances do not converge iota at small radius
SAVE_OUTPUT = True
SHOW_FIGURE = False
OUTPUT = Path("examples/output/16_first_order_qi.png")
VMEC_INPUT = Path("examples/output/input.qi")

print("Solving first-order QI configuration...")
solution = nax.Qic(
    rc=RC, zs=ZS, B0_vals=B0, d_svals=D_SIN, omn_method="buffer", delta=DELTA, nphi=NPHI
)
print("iota:", float(solution.iota))
print("sigma residual:", float(solution.root_report.residual_norm))
print("maximum elongation:", float(solution.elongation.max()))

controls = {"ns_array": (16,), "ftol_array": (VMEC_FTOL,), "niter_array": (30000,)}
export = nax.to_vmec(
    solution, VMEC_INPUT, r=VMEC_RADIUS, mpol=6, ntor=24, ntor_max=24, parameters=controls
)
print("VMEC input:", export.path)
print("maximum R error [m]:", float(export.boundary.maximum_R_reconstruction_error))

figure, ax = plot_b_contours(
    solution, radius=RADIUS, ntheta=NTHETA, levels=np.linspace(0.91, 1.09, 13)
)
for edge in (DELTA, 2 * np.pi - DELTA):
    ax.axvline(edge, color="k", linestyle=":")
if SAVE_OUTPUT:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT, dpi=180, bbox_inches="tight")
    print("saved:", OUTPUT)
if SHOW_FIGURE:
    plt.show()
else:
    plt.close(figure)
