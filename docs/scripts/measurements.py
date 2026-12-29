"""Numbers quoted in the theory, user-guide and development pages, and the
convergence and overview figures.

Writes ``convergence.png``, ``overview.webp``, and ``stellarator_rotation.webp``
and merges every quoted number
into ``measurements.json``.
"""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from common import COLORS, record, savefig, sci

import nearax as nax
from nearax import plasma
from nearax.plotting import surface_coordinates
from nearax.solvers import RootSolveOptions

M: dict[str, object] = {}

# Landreman & Sengupta (2019), section 5.1 (vacuum QA, nfp = 2).
LS51 = dict(rc=[1.0, 0.155, 0.0102], zs=[0.0, 0.154, 0.0111], nfp=2, etabar=0.64, B2c=-0.00322)
# Landreman, Sengupta & Plunk (2019) first-order QA and QH examples.
QA = dict(rc=[1.0, 0.045], zs=[0.0, -0.045], nfp=3, etabar=-0.9)
QH = dict(rc=[1.0, 0.265], zs=[0.0, -0.21], nfp=4, etabar=-0.9)
# Stellarator database configuration 52521 (Curvo et al. 2025): finite pressure, I2 = 0.
DB52521 = dict(
    rc=[1.0, -0.5415884, 0.029195854, 0.0048646266],
    zs=[0.0, -0.57113713, 0.029922731, 0.0041398546],
    nfp=4,
    etabar=1.1396117,
    B2c=-0.050057083,
    p2=-28248.188,
)


def first_order_cases() -> None:
    qa = nax.Qsc(**QA, nphi=31)
    qh = nax.Qsc(**QH, nphi=31)
    M["qa_iota"] = f"{float(qa.iota):.14f}"
    M["qa_axis_length"] = f"{float(qa.axis_length):.12f}"
    M["qa_sigma_residual"] = sci(qa.root_report.residual_norm)
    M["qa_newton_iterations"] = int(qa.root_report.iterations)
    M["qh_iota"] = f"{float(qh.iota):.10f}"
    M["qh_iotaN"] = f"{float(qh.iotaN):.10f}"
    M["qh_helicity"] = int(qh.helicity)


def second_and_third_order() -> None:
    r2 = nax.Qsc(**LS51, nphi=61, order="r2")
    residuals = nax.second_order_residuals(r2)
    M["ls51_iota"] = f"{float(r2.iota):.10f}"
    M["ls51_B20_mean"] = f"{float(r2.B20_mean):.8f}"
    M["ls51_B20_variation"] = f"{float(r2.B20_variation):.6f}"
    M["ls51_r2_residual"] = sci(residuals.maximum_absolute)
    M["ls51_linear_condition"] = f"{float(r2.linear_report.condition_estimate):.3g}"
    M["ls51_r_singularity"] = f"{float(r2.r_singularity):.6f}"
    M["ls51_singularity_residual"] = sci(
        r2.singularity.maximum_residual_norm
        if r2.singularity
        else nax.singularity_diagnostics(r2).maximum_residual_norm
    )
    jet = nax.total_field_jet(r2)
    M["ls51_jet_divergence"] = sci(jet.maximum_divergence)
    M["ls51_jet_asymmetry"] = sci(jet.maximum_derivative_asymmetry)
    M["ls51_jet_gradient_error"] = sci(jet.maximum_gradient_error)
    M["ls51_jet_divergence_gradient"] = sci(jet.maximum_divergence_gradient)
    M["ls51_L_grad_grad_B"] = f"{float(jet.L_grad_grad_B.min()):.4f}"
    for nphi in (61, 121):
        r3 = nax.Qsc(**LS51, nphi=nphi, order="r3")
        M[f"ls51_r3_flux_residual_{nphi}"] = sci(r3.flux_constraint_residual)
        M[f"ls51_r3_consistency_{nphi}"] = sci(r3.consistency_error)


def plasma_split() -> None:
    solution = nax.Qsc(**DB52521, nphi=61, order="r2")
    result = nax.plasma_hessian_on_axis(solution, formal_radius=0.15)
    gradient = result.field
    field = gradient.field
    M["db_formal_radius"] = 0.15
    M["db_r_singularity"] = f"{float(solution.r_singularity):.4f}"
    M["db_matching_scale_error"] = sci(field.maximum_matching_scale_error)
    M["db_field_remainder"] = sci(field.estimated_field_remainder)
    M["db_hessian_remainder"] = sci(result.estimated_hessian_remainder)
    M["db_plasma_fraction_mean"] = f"{float(jnp.mean(jnp.linalg.norm(field.field, axis=-1))):.3e}"
    M["db_external_gradient_asymmetry"] = sci(gradient.maximum_external_asymmetry)
    M["db_external_gradient_trace"] = sci(gradient.maximum_external_trace)
    M["db_external_hessian_symmetry"] = sci(result.maximum_external_symmetry_error)
    M["db_external_hessian_trace"] = sci(result.maximum_external_trace)
    M["db_DMerc"] = f"{float(solution.DMerc_times_r2):.5f}"
    M["db_DWell"] = f"{float(solution.DWell_times_r2):.5f}"
    M["db_iota"] = f"{float(solution.iota):.6f}"
    M["db_plasma_divergence"] = sci(gradient.maximum_divergence)

    # Finite-current channel: Ampere's law for the leading plasma gradient.
    current = nax.Qsc(**{**DB52521, "p2": 0.0}, I2=0.3, nphi=61, order="r2")
    current_gradient = nax.plasma_gradient_on_axis(current, formal_radius=0.15)
    M["current_ampere_error"] = sci(current_gradient.maximum_ampere_error)
    M["current_external_gradient_asymmetry"] = sci(current_gradient.maximum_external_asymmetry)

    # Size of the order switch at I2 = 0 (see plasma_gradient_on_axis).
    near_zero = nax.Qsc(**DB52521, I2=1e-9, nphi=61, order="r2")
    jump = nax.plasma_gradient_on_axis(near_zero, formal_radius=0.15).gradient - gradient.gradient
    M["zero_current_jump"] = sci(jnp.max(jnp.abs(jump)))
    M["zero_current_gradient_norm"] = sci(jnp.max(jnp.abs(gradient.gradient)))


def _uncorrected_axis_integral(solution) -> jax.Array:
    """Punctured trapezoidal rule without the kink correction (reference only)."""

    source_varphi, position, tangent, weights = plasma._full_torus_axis_samples(solution)
    nphi = solution.inputs.nphi
    geometry = solution.geometry
    integrand = plasma.paired_axis_integrand(
        geometry.position_cartesian,
        geometry.curvature,
        geometry.binormal_cartesian,
        source_varphi[None, :] - source_varphi[:nphi, None],
        position[None, :, :],
        tangent[None, :, :],
        geometry.abs_G0_over_B0,
    )
    return jnp.sum(weights[None, :, None] * integrand, axis=1)


def convergence() -> None:
    grid = [15, 21, 31, 41, 61, 81, 121]
    reference_nphi = 361
    ref_r2 = nax.Qsc(**LS51, nphi=reference_nphi, order="r2")
    ref_db = nax.Qsc(**DB52521, nphi=reference_nphi, order="r2")
    ref_integral = nax.regularized_axis_integral(ref_db)[0]
    iota_error, B20_error, divergence, integral_error, integral_plain = [], [], [], [], []
    for nphi in grid:
        r2 = nax.Qsc(**LS51, nphi=nphi, order="r2")
        iota_error.append(abs(float(r2.iota - ref_r2.iota)))
        scale = float(r2.R0[0]) ** 2 / float(r2.inputs.B0)
        B20_error.append(abs(float(r2.B20[0] - ref_r2.B20[0])) * scale)
        divergence.append(
            float(nax.total_field_jet(r2).maximum_divergence)
            * float(r2.R0[0])
            / float(r2.inputs.B0)
        )
        db = nax.Qsc(**DB52521, nphi=nphi, order="r2")
        integral_error.append(
            float(jnp.linalg.norm(nax.regularized_axis_integral(db)[0] - ref_integral))
        )
        integral_plain.append(
            float(jnp.linalg.norm(_uncorrected_axis_integral(db)[0] - ref_integral))
        )
    floor = 1e-16
    figure, axes = plt.subplots(1, 3, figsize=(11.0, 3.4))
    axes[0].semilogy(grid, np.maximum(iota_error, floor), "o-", label=r"$|\iota-\iota_{ref}|$")
    axes[0].semilogy(
        grid, np.maximum(B20_error, floor), "s-", label=r"$|B_{20}-B_{20,ref}|\,R_0^2/B_0$"
    )
    axes[0].set_title("(a) spectral collocation, LS 5.1")
    axes[1].semilogy(grid, divergence, "o-", color=COLORS[2])
    axes[1].set_title(r"(b) field jet: $R_0\max|\nabla\cdot\mathbf{B}|/B_0$")
    axes[2].loglog(grid, integral_plain, "s--", color=COLORS[3], label="punctured trapezoid")
    axes[2].loglog(grid, integral_error, "o-", color=COLORS[1], label="with kink correction")
    h = np.asarray(grid, dtype=float)
    axes[2].loglog(h, integral_plain[0] * (h / h[0]) ** -2, ":", color="grey", label=r"$h^2$")
    axes[2].loglog(h, integral_error[0] * (h / h[0]) ** -4, "-.", color="grey", label=r"$h^4$")
    axes[2].set_xticks(grid)
    axes[2].xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    axes[2].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[2].set_title(r"(c) axis integral $\mathcal{R}(0)$, DB 52521")
    for axis in axes:
        axis.set_xlabel(r"$n_\phi$ per field period")
    axes[0].legend(fontsize=8)
    axes[2].legend(fontsize=8)
    figure.tight_layout()
    savefig(figure, "convergence")
    M["convergence_reference_nphi"] = reference_nphi
    M["convergence_iota_error_61"] = sci(iota_error[grid.index(61)])
    M["convergence_B20_error_61"] = sci(B20_error[grid.index(61)])
    M["convergence_integral_error_61"] = sci(integral_error[grid.index(61)])
    M["convergence_integral_plain_61"] = sci(integral_plain[grid.index(61)])


def differentiation() -> None:
    axis = nax.Axis(rc=LS51["rc"], zs=LS51["zs"], nfp=2)

    def variation(etabar):
        return nax.solve(axis=axis, etabar=etabar, B2c=LS51["B2c"], nphi=61, order=2).B20_variation

    etabar = jnp.asarray(LS51["etabar"])
    _, tangent = jax.jvp(variation, (etabar,), (jnp.ones(()),))
    step = 1e-5
    fd = (variation(etabar + step) - variation(etabar - step)) / (2 * step)
    M["ad_B20_variation_relative_error"] = sci(abs(tangent - fd) / abs(fd))

    def r_singularity(etabar):
        return nax.solve(axis=axis, etabar=etabar, B2c=LS51["B2c"], nphi=61, order=2).r_singularity

    _, tangent = jax.jvp(r_singularity, (etabar,), (jnp.ones(()),))
    fd = (r_singularity(etabar + step) - r_singularity(etabar - step)) / (2 * step)
    M["ad_r_singularity_relative_error"] = sci(abs(tangent - fd) / abs(fd))

    # A deliberately truncated Newton solve returns NaN tangents, never a wrong derivative.
    truncated = RootSolveOptions(max_steps=1)

    def truncated_iota(etabar):
        return nax.solve(axis=axis, etabar=etabar, nphi=61, root_options=truncated).iota

    failed = nax.solve(axis=axis, etabar=etabar, nphi=61, root_options=truncated)
    _, tangent = jax.jvp(truncated_iota, (etabar,), (jnp.ones(()),))
    M["truncated_converged"] = str(bool(failed.root_report.converged))
    M["truncated_tangent"] = str(float(tangent))

    # Timings (machine-specific; median of repeated warm calls).
    def timed(function, repeats=20):
        start = time.perf_counter()
        jax.block_until_ready(function())
        compile_time = time.perf_counter() - start
        samples = []
        for _ in range(repeats):
            start = time.perf_counter()
            jax.block_until_ready(function())
            samples.append(time.perf_counter() - start)
        return compile_time, float(np.median(samples))

    jax.clear_caches()
    compile_r2, warm_r2 = timed(
        lambda: nax.solve(axis=axis, etabar=0.64, B2c=-0.00322, nphi=61, order=2)
    )
    _, warm_r2_new = timed(
        lambda: nax.solve(axis=axis, etabar=0.65, B2c=-0.00322, nphi=61, order=2)
    )
    grad = jax.jit(jax.grad(variation))
    compile_grad, warm_grad = timed(lambda: grad(etabar))
    M["time_r2_compile_s"] = f"{compile_r2:.1f}"
    M["time_r2_warm_ms"] = f"{1e3 * warm_r2:.2g}"
    M["time_r2_newvalue_ms"] = f"{1e3 * warm_r2_new:.2g}"
    M["time_grad_compile_s"] = f"{compile_grad:.1f}"
    M["time_grad_warm_ms"] = f"{1e3 * warm_grad:.2g}"
    M["time_machine"] = f"{jax.devices()[0].platform.upper()}, {__import__('platform').machine()}"


def _closed_surface(
    solution: nax.NearAxisSolution, radius: float, ntheta: int = 72
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from nearax.plotting import surface_field_strength

    x, y, z = (
        np.asarray(value) for value in surface_coordinates(solution, radius=radius, ntheta=ntheta)
    )
    field_strength = np.asarray(surface_field_strength(solution, radius=radius, ntheta=ntheta))
    return tuple(np.concatenate((arr, arr[:1]), axis=0) for arr in (x, y, z, field_strength))


def _render_shaded_surface(
    ax,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    field_strength: np.ndarray,
    *,
    elev: float = 30.0,
    azim: float = -45.0,
    cmap_name: str = "viridis",
    half_extent: float | None = None,
    y_aspect: float = 0.80,
):
    from matplotlib import colormaps
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import Normalize

    pts = np.stack((x, y, z), axis=-1)
    d_th = np.roll(pts[:-1, :-1], -1, axis=0) - np.roll(pts[:-1, :-1], 1, axis=0)
    d_ph = np.roll(pts[:-1, :-1], -1, axis=1) - np.roll(pts[:-1, :-1], 1, axis=1)
    normals = np.cross(d_ph, d_th)
    normals = normals / np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-12)
    centroid = pts[:-1, :-1].mean(axis=0, keepdims=True)
    if np.sum(normals * (pts[:-1, :-1] - centroid)) < 0:
        normals = -normals
    normals = np.concatenate((normals, normals[:, :1]), axis=1)
    normals = np.concatenate((normals, normals[:1, :]), axis=0)

    q_pts = np.stack((pts[:-1, :-1], pts[1:, :-1], pts[1:, 1:], pts[:-1, 1:]), axis=2)
    q_norm = 0.25 * (normals[:-1, :-1] + normals[1:, :-1] + normals[1:, 1:] + normals[:-1, 1:])
    q_norm = q_norm / np.maximum(np.linalg.norm(q_norm, axis=-1, keepdims=True), 1e-12)
    q_b = 0.25 * (
        field_strength[:-1, :-1]
        + field_strength[1:, :-1]
        + field_strength[1:, 1:]
        + field_strength[:-1, 1:]
    )

    el = np.deg2rad(elev)
    az = np.deg2rad(azim)
    cam_dir = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    right = np.cross(np.array([0.0, 0.0, 1.0]), cam_dir)
    right /= np.linalg.norm(right)
    up = np.cross(cam_dir, right)

    center = 0.5 * (pts.min(axis=(0, 1)) + pts.max(axis=(0, 1)))
    p_rel = q_pts - center
    u = np.einsum("...i,i->...", p_rel, right)
    v = np.einsum("...i,i->...", p_rel, up)
    depth = np.einsum("...i,i->...", p_rel, cam_dir).mean(axis=-1)

    order = np.argsort(depth.ravel())
    verts = np.stack((u, v), axis=-1).reshape(-1, 4, 2)[order]
    n_flat = q_norm.reshape(-1, 3)[order]
    b_flat = q_b.reshape(-1)[order]

    key_light = 0.45 * right + 0.55 * up + 0.70 * cam_dir
    key_light /= np.linalg.norm(key_light)
    fill_light = -0.55 * right - 0.20 * up + 0.80 * cam_dir
    fill_light /= np.linalg.norm(fill_light)
    half_vec = key_light + cam_dir
    half_vec /= np.linalg.norm(half_vec)

    ndotl1 = np.clip(n_flat @ key_light, 0.0, 1.0)
    ndotl2 = np.clip(n_flat @ fill_light, 0.0, 1.0)
    spec = 0.12 * np.power(np.clip(n_flat @ half_vec, 0.0, 1.0), 24.0)
    shade = 0.48 + 0.44 * ndotl1 + 0.16 * ndotl2

    norm = Normalize(float(field_strength.min()), float(field_strength.max()))
    cmap = colormaps[cmap_name]
    rgba = cmap(norm(b_flat))
    rgb = np.clip(rgba[:, :3] * shade[:, None] + spec[:, None], 0.0, 1.0)
    facecolors = np.concatenate((rgb, np.ones((len(rgb), 1))), axis=1)

    poly = PolyCollection(
        verts, facecolors=facecolors, edgecolors=facecolors, linewidths=0.4, antialiaseds=False
    )
    ax.add_collection(poly)
    if half_extent is None:
        half_extent = 1.06 * max(np.abs(u).max(), np.abs(v).max() / y_aspect)
    ax.set_xlim(-half_extent, half_extent)
    ax.set_ylim(-half_extent * y_aspect, half_extent * y_aspect)
    ax.set_aspect("equal")
    ax.axis("off")
    return norm, cmap


def overview() -> None:
    import io

    from common import FIGURE_DIR
    from matplotlib.cm import ScalarMappable
    from PIL import Image

    qa = nax.Qsc.from_paper("precise QA", nphi=141, order="r2")
    qh = nax.Qsc.from_paper("2022 QH nfp4 well", nphi=121, order="r2")
    qi = nax.Qic(
        rc=[1.0, 0.0, -0.2],
        zs=[0.0, 0.0, 0.35],
        nfp=1,
        B0_vals=[1.0, 0.1],
        d_svals=[0.0, 1.08, 0.26, 0.46],
        omn_method="simple-fourier",
        k_buffer=5,
        nphi=181,
    )

    figure = plt.figure(figsize=(13.2, 4.4), dpi=220, facecolor="white")
    panels = (
        (
            qa,
            0.15,
            30.0,
            -55.0,
            "Quasi-axisymmetric (QA)",
            r"precise QA, $n_{\mathrm{fp}}=2$, $r^2$",
        ),
        (qh, 0.12, 32.0, -40.0, "Quasi-helical (QH)", r"2022 QH well, $n_{\mathrm{fp}}=4$, $r^2$"),
        (
            qi,
            0.08,
            34.0,
            -55.0,
            "Quasi-isodynamic (QI)",
            r"smooth Fourier, $n_{\mathrm{fp}}=1$, $r^1$",
        ),
    )
    for idx, (sol, rad, elev, azim, title, subtitle) in enumerate(panels):
        x, y, z, field_strength = _closed_surface(sol, radius=rad, ntheta=72)
        ax = figure.add_axes([0.015 + idx * 0.33, 0.18, 0.31, 0.67])
        norm, cmap = _render_shaded_surface(ax, x, y, z, field_strength, elev=elev, azim=azim)
        ax.text(
            0.5,
            1.09,
            title,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=11.5,
            fontweight="bold",
            color="#1a1a1a",
        )
        ax.text(
            0.5,
            1.01,
            subtitle,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=9.2,
            color="#4a4a4a",
        )
        cax = figure.add_axes([0.065 + idx * 0.33, 0.105, 0.21, 0.032])
        cb = figure.colorbar(
            ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal"
        )
        cb.set_label("|B| [T]", fontsize=9.0, color="#222222", labelpad=2)
        cb.ax.tick_params(labelsize=8.2, colors="#333333")
        cb.locator = plt.MaxNLocator(4)
        cb.update_ticks()
        cb.ax.grid(False)

    buf = io.BytesIO()
    figure.savefig(buf, format="png", dpi=220, facecolor="white", bbox_inches=None)
    plt.close(figure)
    buf.seek(0)
    image = Image.open(buf).convert("RGB")
    image = image.resize((1360, round(image.height * 1360 / image.width)), Image.Resampling.LANCZOS)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    overview_path = FIGURE_DIR / "overview.webp"
    image.save(overview_path, format="WEBP", quality=88, method=6)
    print(f"wrote {overview_path} ({overview_path.stat().st_size / 1024:.1f} kB)")

    x_qh, y_qh, z_qh, b_qh = _closed_surface(qh, radius=0.12, ntheta=72)
    pts_qh = np.stack((x_qh, y_qh, z_qh), axis=-1)
    center_qh = 0.5 * (pts_qh.min(axis=(0, 1)) + pts_qh.max(axis=(0, 1)))
    max_r = float(np.linalg.norm(pts_qh - center_qh, axis=-1).max())
    frames = []
    n_frames = 36
    for k in range(n_frames):
        az = -40.0 + 90.0 * (k / n_frames)
        frame_fig = plt.figure(figsize=(5.2, 4.3), dpi=200, facecolor="white")
        ax = frame_fig.add_axes([0.02, 0.14, 0.96, 0.72])
        norm, cmap = _render_shaded_surface(
            ax, x_qh, y_qh, z_qh, b_qh, elev=30.0, azim=az, half_extent=max_r * 1.03
        )
        ax.text(
            0.5,
            1.09,
            "Quasi-helical stellarator (QH)",
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
            color="#1a1a1a",
        )
        ax.text(
            0.5,
            1.01,
            r"2022 QH well, $n_{\mathrm{fp}}=4$, $r=0.12\ \mathrm{m}$",
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=8.8,
            color="#4a4a4a",
        )
        cax = frame_fig.add_axes([0.23, 0.08, 0.54, 0.032])
        cb = frame_fig.colorbar(
            ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal"
        )
        cb.set_label("|B| [T]", fontsize=8.8, color="#222222", labelpad=2)
        cb.ax.tick_params(labelsize=8.0, colors="#333333")
        cb.locator = plt.MaxNLocator(4)
        cb.update_ticks()
        cb.ax.grid(False)
        frame_buf = io.BytesIO()
        frame_fig.savefig(frame_buf, format="png", dpi=200, facecolor="white", bbox_inches=None)
        plt.close(frame_fig)
        frame_buf.seek(0)
        frame_img = Image.open(frame_buf).convert("RGB")
        frame_img = frame_img.resize(
            (520, round(frame_img.height * 520 / frame_img.width)), Image.Resampling.LANCZOS
        )
        frames.append(frame_img)

    rot_path = FIGURE_DIR / "stellarator_rotation.webp"
    frames[0].save(
        rot_path,
        format="WEBP",
        save_all=True,
        append_images=frames[1:],
        duration=55,
        loop=0,
        quality=80,
        method=6,
    )
    print(f"wrote {rot_path} ({rot_path.stat().st_size / 1024:.1f} kB)")
    M["overview_radius"] = 0.12


if __name__ == "__main__":
    first_order_cases()
    second_and_third_order()
    plasma_split()
    differentiation()
    convergence()
    overview()
    for key, value in sorted(M.items()):
        print(f"{key:40s} {value}")
    record("measurements.py", M)
