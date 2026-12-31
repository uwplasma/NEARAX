"""Compare five field-line labels and a spline amplitude on one quasi-isodynamic axis.

The labels ``omn_method`` differ in how they leave omnigenity near the field maximum. The
last case keeps the ``simple-fourier`` label and gives ``d / curvature`` as a spline.
"""

from pathlib import Path

import jax
import matplotlib.pyplot as plt
import numpy as np

import nearax as nax

jax.config.update("jax_enable_x64", True)

D_BAR = 0.5183783762725197
CASE = dict(  # one-period axis of Jorge et al., J. Plasma Phys. 88, 175880504 (2022)
    rc=[1.0, 0.0, -0.4056622889934463, 0.0, 0.07747378220100756, 0.0, -0.007803860877024245],
    zs=[0.0, 0.0, -0.24769666390049602, 0.0, 0.06767352436978152, 0.0, -0.006980621303449165]
    + [0.0, -0.0006816270917189934, 0.0, -1.4512784317099981e-05, 0.0, -2.839050532138523e-06],
    B0_vals=[1.0, 0.16915531046156507],
    d_over_curvature=D_BAR,
    d_svals=[0.0, 0.003563114185517955],
    nphi=301,
)
KNOTS = D_BAR * np.array([0.96, 1.0, 1.04, 1.02, 0.98])
METHODS = {
    "buffer": dict(omn_method="buffer", delta=0.2 * np.pi),
    "non-zone": dict(omn_method="non-zone", k_buffer=3),
    "non-zone-smoother": dict(omn_method="non-zone-smoother", k_buffer=3, p_buffer=4),
    "non-zone-fourier": dict(omn_method="non-zone-fourier", k_buffer=3),
    "simple-fourier": dict(omn_method="simple-fourier", k_buffer=5),
    "spline": dict(omn_method="simple-fourier", k_buffer=5)
    | dict(d_over_curvature=0.0, d_over_curvature_spline=KNOTS),
}
FIGURE = Path("examples/output/17_qi_smoothness_comparison.png")

figure, axes = plt.subplots(2, 2, figsize=(11.0, 7.6))
print("Method                  iota  max_elong  min_L_gradB  trace_err  sigma_tail  w_half  w_inner")
for name, method in METHODS.items():
    sol = nax.Qic(**CASE | method)
    grad_B = np.asarray(sol.grad_B_axis)
    trace_error = np.abs(np.trace(grad_B, axis1=1, axis2=2)).max() / np.abs(grad_B).max()
    spectrum = np.abs(np.fft.rfft(sol.sigma))
    spectrum /= spectrum.max()
    tail = np.sqrt(np.mean(spectrum[len(spectrum) // 2 :] ** 2))
    # Omnigenity is a = y = varphi - pi, so that w = 1 - da/dvarphi vanishes. B0 is below its
    # mean for |y| < pi / 2, and the zones of the "buffer" label start at |y| = 0.8 pi.
    window, y = np.abs(sol.qi.window), np.asarray(sol.varphi) - np.pi
    w_half, w_inner = (window[np.abs(y) < part * np.pi].max() for part in (0.5, 0.8))
    print(
        f"{name:<17} {float(sol.iota):10.6f} {float(sol.elongation.max()):10.4f} "
        f"{float(sol.L_grad_B.min()):12.5f} {trace_error:10.2e} {tail:11.2e} "
        f"{w_half:7.4f} {w_inner:8.4f}"
    )
    # alpha = iotaN * a + pi * (0.5 - helicity)
    label = (sol.alpha - np.pi * (0.5 - sol.helicity)) / sol.iotaN
    style = "--" if name == "spline" else "-"
    axes[0, 0].plot(sol.varphi, label - y, style, label=name)
    axes[0, 1].plot(sol.varphi, sol.qi.window, style)
    axes[1, 0].plot(sol.varphi, sol.sigma, style)
    axes[1, 1].semilogy(np.maximum(spectrum, 1e-16), style)

axes[0, 0].set(title=r"Departure from omnigenity: $a(\varphi) - y$", xlabel=r"$\varphi$")
axes[0, 1].set(title=r"Window factor: $w = 1 - da/d\varphi$", xlabel=r"$\varphi$")
axes[1, 0].set(title=r"First-order $\sigma(\varphi)$", xlabel=r"$\varphi$")
axes[1, 1].set(title=r"Normalized spectrum of $\sigma$", xlabel=r"mode in cylindrical $\phi$")
axes[0, 0].legend(fontsize=8)
figure.tight_layout()
FIGURE.parent.mkdir(parents=True, exist_ok=True)
figure.savefig(FIGURE, dpi=180, bbox_inches="tight")
print("saved:", FIGURE)
