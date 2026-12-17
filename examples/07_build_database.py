"""Build a small finite-pressure database and check a batched sensitivity."""

import csv
from pathlib import Path

import jax
import matplotlib.pyplot as plt
import numpy as np

import pyqsc_jax as qsc

NPHI = 31
I2 = 0.9
P2 = -600000.0
BATCH_SIZE = 4
MAX_ELONGATION = 3.0
MIN_RADIUS = 0.08
SAVE_OUTPUT = True
SHOW_FIGURE = False
OUTPUT = Path("examples/output/07_build_database")
ETABAR = np.linspace(0.75, 1.15, 5)
B2C = np.linspace(-0.9, -0.5, 3)
AXIS = qsc.Axis(rc=[1.0, 0.09], zs=[0.0, -0.09], nfp=2)


def evaluate(eta, b2c):
    s = qsc.solve(axis=AXIS, etabar=eta, B2c=b2c, I2=I2, p2=P2, nphi=NPHI, order=2)
    valid = s.root_report.converged & s.linear_report.converged
    return s.B20_residual**2, (s.iota, s.elongation.max(), s.r_singularity, s.DMerc_times_r2, valid)


def scan(cases, size):
    """Pad with a real case to keep one compiled shape, then discard the padding."""
    if size < 1:
        raise ValueError("BATCH_SIZE must be positive")
    batch = jax.jit(jax.vmap(jax.value_and_grad(evaluate, has_aux=True)))
    for start in range(0, len(cases), size):
        chunk = cases[start : start + size]
        padded = np.pad(chunk, ((0, size - len(chunk)), (0, 0)), mode="edge")
        (loss, (iota, elong, radius, mercier, solved)), slope = jax.device_get(batch(*padded.T))
        for j, (eta, b2c) in enumerate(chunk):
            values = (loss[j], slope[j], iota[j], elong[j], radius[j], mercier[j])
            valid = bool(solved[j] and np.isfinite(values).all())
            keep = (
                valid and elong[j] <= MAX_ELONGATION and radius[j] >= MIN_RADIUS and mercier[j] > 0
            )
            yield (start + j, eta, b2c, *values, valid, keep)


cases = np.array([(eta, b) for eta in ETABAR for b in B2C])
print("Solving", len(cases), "cases...")
rows = list(scan(cases, BATCH_SIZE))
selected = [row for row in rows if row[-1]]
print("Selected", len(selected), "of", len(rows))
for row in sorted(selected, key=lambda r: r[3])[:3]:
    print(f"case {row[0]}: etabar={row[1]:g}, B2c={row[2]:g}, squared residual={row[3]:.6g}")

figure, ax = plt.subplots()
for group, label in [(rows, "All"), (selected, "Selected")]:
    ax.scatter([r[1] for r in group], [r[2] for r in group], label=label)
ax.set(xlabel=r"$\bar\eta$ [1/m]", ylabel=r"$B_{2c}$ [T/m²]")
ax.legend()
if SAVE_OUTPUT:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            "id etabar B2c loss d_loss_d_etabar iota elongation r_singularity "
            "DMerc_times_r2 valid selected".split()
        )
        writer.writerows(rows)
    figure.savefig(OUTPUT.with_suffix(".png"), dpi=150)
if SHOW_FIGURE:
    plt.show()
else:
    plt.close(figure)
