"""Construct a first-order quasi-isodynamic field and plot |B| in Boozer angles."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import pyqsc_jax as qsc
from pyqsc_jax.plotting import surface_field_strength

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
solution = qsc.Qic(
    rc=RC, zs=ZS, B0_vals=B0, d_svals=D_SIN, omn_method="buffer", delta=DELTA, nphi=NPHI
)
print("iota:", float(solution.iota))
print("sigma residual:", float(solution.root_report.residual_norm))
print("maximum elongation:", float(solution.elongation.max()))

controls = {"ns_array": (16,), "ftol_array": (VMEC_FTOL,), "niter_array": (30000,)}
export = qsc.to_vmec(
    solution, VMEC_INPUT, r=VMEC_RADIUS, mpol=6, ntor=24, ntor_max=24, parameters=controls
)
print("VMEC input:", export.path)
print("maximum R error [m]:", float(export.boundary.maximum_R_reconstruction_error))

strength = np.asarray(surface_field_strength(solution, radius=RADIUS, ntheta=NTHETA))[:, :-1]
varphi = np.asarray(solution.varphi)
theta = np.linspace(0, 2 * np.pi, NTHETA + 1)
figure, ax = plt.subplots(figsize=(6.0, 4.2))
contours = ax.contour(
    varphi, theta, np.vstack((strength, strength[:1])), levels=np.linspace(0.91, 1.09, 13)
)
figure.colorbar(contours, ax=ax, label="|B| [T]")
ax.plot(varphi, 0.5 + float(solution.iota) * varphi, "k--")
for edge in (DELTA, 2 * np.pi - DELTA):
    ax.axvline(edge, color="k", linestyle=":")
ax.set(xlabel=r"$\varphi$", ylabel=r"$\theta$", ylim=(0, 2 * np.pi))
figure.tight_layout()
if SAVE_OUTPUT:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT, dpi=180, bbox_inches="tight")
    print("saved:", OUTPUT)
if SHOW_FIGURE:
    plt.show()
else:
    plt.close(figure)
