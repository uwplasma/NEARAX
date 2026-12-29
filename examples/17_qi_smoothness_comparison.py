"""Compare smooth first-order QI field-line label and amplitude methods in NEARAX.

Compares six configurations on the single-period QI axis of Jorge et al. (2022):
1. ``buffer``: quartic C^2 buffer zones (Plunk, Landreman & Helander 2019).
2. ``non-zone``: global x^(2k+1) departure (Camacho Mata et al. 2022).
3. ``non-zone-smoother``: two-power departure with continuous a'' at the maximum.
4. ``non-zone-fourier``: 5-mode Fourier truncation of ``non-zone``.
5. ``simple-fourier``: k-mode sine series with exact a'(0) = 1 at the minimum
   (Rodriguez, Plunk & Jorge 2025).
6. ``spline``: ``simple-fourier`` label with degree-7 periodic even ``d_over_curvature_spline``.

Run with ``--plot`` to save a four-panel comparison figure.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import jax.numpy as jnp
import numpy as np

import nearax as nax

# Single-period QI axis from Jorge et al., J. Plasma Phys. 88, 175880504 (2022).
RC = [1.0, 0.0, -0.4056622889934463, 0.0, 0.07747378220100756, 0.0, -0.007803860877024245]
ZS = [
    0.0,
    0.0,
    -0.24769666390049602,
    0.0,
    0.06767352436978152,
    0.0,
    -0.006980621303449165,
    0.0,
    -0.0006816270917189934,
    0.0,
    -1.4512784317099981e-05,
    0.0,
    -2.839050532138523e-06,
]
B0_VALS = [1.0, 0.16915531046156507]
D_BAR = 0.5183783762725197
D_SVALS = [0.0, 0.003563114185517955]
NPHI = 301


def fourier_tail_ratio(signal: np.ndarray) -> float:
    """RMS amplitude of the upper half of the cylindrical-phi rFFT spectrum, normalized by peak."""

    spectrum = np.abs(np.fft.rfft(np.asarray(signal)))
    cutoff = len(spectrum) // 2
    return float(np.sqrt(np.mean(spectrum[cutoff:] ** 2)) / np.max(spectrum))


def grad_b_trace_error(solution: nax.NearAxisSolution) -> float:
    """Relative max trace error of grad B on axis (should vanish in vacuum)."""

    grad_b = np.asarray(solution.grad_B_axis)
    trace = np.abs(np.trace(grad_b, axis1=1, axis2=2))
    return float(np.max(trace) / np.max(np.abs(grad_b)))


def build_cases(nphi: int = NPHI) -> dict[str, nax.NearAxisSolution]:
    """Solve six comparison configurations (five label modes plus a spline amplitude variant)."""

    base = dict(rc=RC, zs=ZS, B0_vals=B0_VALS, d_over_curvature=D_BAR, d_svals=D_SVALS, nphi=nphi)
    spline_knots = [D_BAR * 0.96, D_BAR * 1.00, D_BAR * 1.04, D_BAR * 1.02, D_BAR * 0.98]
    configs = {
        "buffer": base | dict(omn_method="buffer", delta=0.2 * np.pi),
        "non-zone": base | dict(omn_method="non-zone", k_buffer=3),
        "non-zone-smoother": base | dict(omn_method="non-zone-smoother", k_buffer=3, p_buffer=4),
        "non-zone-fourier": base | dict(omn_method="non-zone-fourier", k_buffer=3),
        "simple-fourier": base | dict(omn_method="simple-fourier", k_buffer=5),
        "spline": base
        | dict(
            omn_method="simple-fourier",
            k_buffer=5,
            d_over_curvature=0.0,
            d_over_curvature_spline=spline_knots,
        ),
    }
    return {name: nax.Qic(**kwargs) for name, kwargs in configs.items()}


def print_summary(solutions: dict[str, nax.NearAxisSolution]) -> None:
    """Print a compact table of physics and smoothness metrics."""

    header = (
        f"{'Method':<19} {'iota':>10} {'max_elong':>10} {'min_L_gradB':>12} "
        f"{'trace_err':>10} {'sigma_tail':>11}"
    )
    print(header)
    print("-" * len(header))
    for name, sol in solutions.items():
        min_l = float(jnp.min(sol.L_grad_B))
        print(
            f"{name:<19} {float(sol.iota):10.6f} {float(jnp.max(sol.elongation)):10.4f} "
            f"{min_l:12.5f} {grad_b_trace_error(sol):10.2e} {fourier_tail_ratio(sol.sigma):11.2e}"
        )


def save_comparison_plot(solutions: dict[str, nax.NearAxisSolution], output: Path) -> None:
    """Save a 2x2 figure comparing label a, window 1-a', sigma, and cylindrical-phi rFFT decay."""

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.6))
    for name, sol in solutions.items():
        varphi = np.asarray(sol.varphi)
        y = varphi - np.pi / sol.nfp
        # Recover a(varphi) from alpha = iotaN * a + pi * (0.5 - helicity)
        a_label = (np.asarray(sol.alpha) - np.pi * (0.5 - float(sol.helicity))) / float(sol.iotaN)
        window = np.asarray(sol.qi.window)
        sigma = np.asarray(sol.sigma)
        spec = np.abs(np.fft.rfft(sigma))
        spec = np.maximum(spec / np.max(spec), 1e-16)
        modes = np.arange(len(spec))

        style = "--" if name == "spline" else "-"
        axes[0, 0].plot(varphi, a_label - y, linestyle=style, label=name)
        axes[0, 1].plot(varphi, window, linestyle=style, label=name)
        axes[1, 0].plot(varphi, sigma, linestyle=style, label=name)
        axes[1, 1].semilogy(modes, spec, linestyle=style, label=name)

    axes[0, 0].set(title="Departure from omnigenity: $a(\\varphi) - y$", xlabel="$\\varphi$")
    axes[0, 1].set(title="Window factor: $w = 1 - da/d\\varphi$", xlabel="$\\varphi$")
    axes[1, 0].set(title="First-order $\\sigma(\\varphi)$", xlabel="$\\varphi$")
    axes[1, 1].set(
        title=(
            "Normalized cylindrical-$\\phi$ rFFT spectrum "
            "$|\\hat{\\sigma}_k| / \\max|\\hat{\\sigma}|$"
        ),
        xlabel="Cylindrical-$\\phi$ Fourier mode $k$",
        ylim=(1e-15, 2.0),
    )
    axes[0, 0].legend(fontsize=8, loc="best")
    for ax in axes.flat:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved comparison figure to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nphi", type=int, default=NPHI, help="Odd toroidal grid size.")
    parser.add_argument("--plot", action="store_true", help="Save comparison figure.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("qi_smoothness_comparison.png"),
        help="Output path when --plot is passed.",
    )
    args = parser.parse_args()

    solutions = build_cases(nphi=args.nphi)
    print_summary(solutions)
    if args.plot:
        save_comparison_plot(solutions, args.output)


if __name__ == "__main__":
    main()
