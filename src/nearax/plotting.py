"""Matplotlib plotting helpers that return their figure objects.

Matplotlib, the plasma module and the VMEC surface code are imported lazily,
so importing this module has no side effects.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np

from nearax.geometry import Axis, evaluate_axis
from nearax.models import NearAxisSolution

if TYPE_CHECKING:
    from nearax.plasma import PlasmaHessianData
    from nearax.vmec_fit import VmecFit


def _matplotlib():
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise ImportError(
            "Plotting requires Matplotlib. Install it with 'python -m pip install matplotlib'."
        ) from error
    return plt


def plot_axis(
    solution_or_axis: NearAxisSolution | Axis,
    *,
    ax: Any = None,
    samples: int = 361,
    label: str | None = None,
    **plot_kwargs: Any,
):
    """Plot a full-torus magnetic axis and return ``(figure, axes)``."""

    if not isinstance(samples, int) or isinstance(samples, bool) or samples < 4:
        raise ValueError("samples must be an integer >= 4.")
    axis = (
        solution_or_axis.inputs.axis
        if isinstance(solution_or_axis, NearAxisSolution)
        else solution_or_axis
    )
    if not isinstance(axis, Axis):
        raise TypeError("solution_or_axis must be an Axis or NearAxisSolution.")
    phi = jnp.linspace(0, 2 * jnp.pi, samples)
    axis_samples = evaluate_axis(axis, phi)
    x = axis_samples.R * jnp.cos(phi)
    y = axis_samples.R * jnp.sin(phi)
    z = axis_samples.Z

    plt = _matplotlib()
    created = ax is None
    if created:
        figure = plt.figure(figsize=(5.5, 4.5))
        ax = figure.add_subplot(111, projection="3d")
    else:
        figure = ax.figure
    defaults = {"linewidth": 2.0}
    defaults.update(plot_kwargs)
    ax.plot(np.asarray(x), np.asarray(y), np.asarray(z), label=label, **defaults)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    # A fresh axes is fitted to this axis; a reused one keeps everything already drawn.
    set_axes_equal(ax, *((x, y, z) if created else ()))
    if label is not None:
        ax.legend()
    plt.tight_layout()
    return figure, ax


def surface_coordinates(
    solution: NearAxisSolution, *, radius: float = 0.05, ntheta: int = 32
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return full-torus Cartesian coordinates of a near-axis surface."""

    if radius <= 0:
        raise ValueError("radius must be positive.")
    if not isinstance(ntheta, int) or isinstance(ntheta, bool) or ntheta < 4:
        raise ValueError("ntheta must be an integer >= 4.")
    theta = jnp.linspace(0, 2 * jnp.pi, ntheta, endpoint=False)[:, None]
    phi0 = solution.phi[None, :]
    from nearax.vmec import frenet_displacements

    X, Y, Z = frenet_displacements(solution, jnp.asarray(radius), theta, phi0)
    axis_position = jnp.stack(
        (solution.R0 * jnp.cos(solution.phi), solution.R0 * jnp.sin(solution.phi), solution.Z0),
        axis=-1,
    )
    period_position = (
        axis_position[None, :, :]
        + X[..., None] * solution.geometry.normal_cartesian[None, :, :]
        + Y[..., None] * solution.geometry.binormal_cartesian[None, :, :]
        + Z[..., None] * solution.geometry.tangent_cartesian[None, :, :]
    )
    period = 2 * jnp.pi / solution.inputs.axis.nfp
    period_angles = jnp.arange(solution.inputs.axis.nfp) * period
    cosine = jnp.cos(period_angles)[None, :, None]
    sine = jnp.sin(period_angles)[None, :, None]
    x_period = period_position[..., 0][:, None, :]
    y_period = period_position[..., 1][:, None, :]
    x = x_period * cosine - y_period * sine
    y = x_period * sine + y_period * cosine
    z = jnp.broadcast_to(period_position[..., 2][:, None, :], x.shape)
    return tuple(_close_toroidally(values.reshape(ntheta, -1)) for values in (x, y, z))


def _close_toroidally(values: jax.Array) -> jax.Array:
    return jnp.concatenate((values, values[:, :1]), axis=1)


def surface_field_strength(
    solution: NearAxisSolution, *, radius: float = 0.05, ntheta: int = 32
) -> jax.Array:
    """Near-axis ``|B|`` [T] on the :func:`surface_coordinates` grid.

    ``|B| = B0 (1 + r curvature (X1c cos(vartheta) + X1s sin(vartheta)))`` at first order
    (``r etabar cos(vartheta)`` in quasisymmetry), plus
    ``r**2 (B20 + B2c cos(2 vartheta) + B2s sin(2 vartheta))`` for ``r2``/``r3`` solutions,
    with the helical angle ``vartheta = theta - (iota - iotaN) varphi`` at each axis node.
    The ``r**3`` field strength is not included.
    """

    inputs = solution.inputs
    theta = jnp.linspace(0, 2 * jnp.pi, ntheta, endpoint=False)[:, None]
    helical = theta - (solution.iota - solution.iotaN) * solution.varphi[None, :]
    first = solution.X1c * jnp.cos(helical) + solution.X1s * jnp.sin(helical)
    field_strength = solution.B0 * (1 + radius * solution.curvature * first)
    if solution.second_order is not None:
        B2c = solution.B2c[None, :] if jnp.ndim(solution.B2c) == 1 else solution.B2c
        B2s = solution.B2s[None, :] if jnp.ndim(solution.B2s) == 1 else solution.B2s
        field_strength = field_strength + radius**2 * (
            solution.B20[None, :] + B2c * jnp.cos(2 * helical) + B2s * jnp.sin(2 * helical)
        )
    return _close_toroidally(jnp.tile(field_strength, (1, inputs.axis.nfp)))


def surface_normal_field_error(
    solution: NearAxisSolution, field: Any, *, radius: float = 0.05, ntheta: int = 32
) -> np.ndarray:
    """Relative normal field ``B.n / |B|`` on the :func:`surface_coordinates` grid.

    ``field`` is a callable mapping Cartesian points ``(n, 3)`` [m] to Cartesian ``B``
    ``(n, 3)`` [T] (e.g. a vmapped ESSOS ``BiotSavart.B``), or an array of shape
    ``(ntheta, nphi_plot, 3)`` already evaluated on that grid. ``n`` is the outward unit
    normal of the surface, from centred periodic differences of the sampled surface.
    """

    x, y, z = (np.asarray(v) for v in surface_coordinates(solution, radius=radius, ntheta=ntheta))
    points = np.stack((x, y, z), axis=-1)
    if callable(field):
        B = np.asarray(field(jnp.asarray(points.reshape(-1, 3)))).reshape(points.shape)
    else:
        B = np.asarray(field)
        if B.shape != points.shape:
            raise ValueError(f"field array must have shape {points.shape}.")
    periodic = points[:, :-1]  # drop the toroidal closing column
    d_theta = np.roll(periodic, -1, axis=0) - np.roll(periodic, 1, axis=0)
    d_phi = np.roll(periodic, -1, axis=1) - np.roll(periodic, 1, axis=1)
    normal = np.cross(d_phi, d_theta)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    outward = periodic - periodic.mean(axis=0, keepdims=True)  # from each section's centroid
    normal *= np.sign(np.sum(normal * outward))
    normal = np.concatenate((normal, normal[:, :1]), axis=1)
    return np.sum(B * normal, axis=-1) / np.linalg.norm(B, axis=-1)


def plot_surface_3d(
    solution: NearAxisSolution,
    *,
    radius: float = 0.05,
    ntheta: int = 32,
    ax: Any = None,
    cmap: str = "viridis",
    alpha: float = 0.9,
    plot_axis_line: bool = True,
    color_by: str = "B",
    field: Any = None,
    colorbar: bool = True,
    **surface_kwargs: Any,
):
    """Plot a full-torus near-axis surface with equal x, y, z scales; return ``(figure, axes)``.

    ``color_by`` selects the colouring: ``"B"`` (default) the near-axis ``|B|`` of
    :func:`surface_field_strength`; ``"height"`` the height ``z``; ``"Bn"`` the relative
    normal error ``log10(|B.n|/|B|)`` of an external ``field`` (see
    :func:`surface_normal_field_error`), e.g. coils checked against the surface.
    The ``"Bn"`` scale spans at most four decades below its maximum, so isolated zeros of
    ``B.n`` do not wash out the map. ``colorbar`` adds a labelled colorbar.
    """

    if color_by not in ("height", "B", "Bn"):
        raise ValueError("color_by must be 'height', 'B' or 'Bn'.")
    if color_by == "Bn" and field is None:
        raise ValueError("color_by='Bn' needs a field: a callable B(points) or an array.")
    x, y, z = surface_coordinates(solution, radius=radius, ntheta=ntheta)
    plt = _matplotlib()
    from matplotlib import colormaps
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    if ax is None:
        figure = plt.figure(figsize=(6.0, 4.8))
        ax = figure.add_subplot(111, projection="3d")
    else:
        figure = ax.figure
    if color_by == "B":
        values = np.asarray(surface_field_strength(solution, radius=radius, ntheta=ntheta))
        label = "|B| [T]"
    elif color_by == "Bn":
        error = np.abs(surface_normal_field_error(solution, field, radius=radius, ntheta=ntheta))
        values = np.log10(np.maximum(error, np.finfo(float).tiny))
        label = r"$\log_{10}(|B\cdot n|/|B|)$"
    else:
        values = np.asarray(z)
        label = "z [m]"
    closed = [np.concatenate((v, v[:1]), axis=0) for v in map(np.asarray, (x, y, z, values))]
    lower = closed[3].min() if color_by != "Bn" else max(closed[3].min(), closed[3].max() - 4)
    norm = Normalize(lower, closed[3].max(), clip=True)
    colormap = colormaps[cmap]
    defaults = {
        "facecolors": colormap(norm(closed[3])),
        "shade": False,
        "linewidth": 0,
        "antialiased": True,
        "alpha": alpha,
    }
    defaults.update(surface_kwargs)
    ax.plot_surface(*closed[:3], **defaults)
    if colorbar:
        bar = figure.colorbar(ScalarMappable(norm=norm, cmap=colormap), ax=ax, shrink=0.7)
        bar.set_label(label)
    if plot_axis_line:
        phi = jnp.linspace(0, 2 * jnp.pi, 361)
        axis_samples = evaluate_axis(solution.inputs.axis, phi)
        ax.plot(
            np.asarray(axis_samples.R * jnp.cos(phi)),
            np.asarray(axis_samples.R * jnp.sin(phi)),
            np.asarray(axis_samples.Z),
            color="black",
            linewidth=1.8,
        )
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    set_axes_equal(ax, *closed[:3])
    plt.tight_layout()
    return figure, ax


def plot_b_contours(
    solution: NearAxisSolution,
    *,
    radius: float = 0.05,
    ntheta: int = 64,
    levels: Any = 20,
    fill: bool = False,
    field_line: bool = True,
    colorbar: bool = True,
    ax: Any = None,
    **contour_kwargs: Any,
):
    """Plot contours of :func:`surface_field_strength` over one field period in Boozer angles.

    ``fill`` draws filled contours, and ``field_line`` adds a dashed field line, of slope
    ``iota``, through the centre of the plot. ``levels`` and ``contour_kwargs`` go to Matplotlib.
    """

    plt = _matplotlib()
    if ax is None:
        figure, ax = plt.subplots(figsize=(6.0, 4.2))
    else:
        figure = ax.figure
    strength = np.asarray(surface_field_strength(solution, radius=radius, ntheta=ntheta))
    nphi = solution.inputs.nphi
    strength = np.concatenate((strength, strength[:1]))[:, : nphi + 1]
    period = 2 * np.pi / solution.inputs.axis.nfp
    varphi = np.asarray(solution.varphi)
    varphi = np.append(varphi, varphi[0] + period)
    theta = np.linspace(0, 2 * np.pi, ntheta + 1)
    draw = ax.contourf if fill else ax.contour
    contours = draw(varphi, theta, strength, levels=levels, **contour_kwargs)
    if colorbar:
        figure.colorbar(contours, ax=ax, label="|B| [T]")
    if field_line:
        middle = varphi[0] + period / 2
        ax.plot(varphi, np.pi + float(solution.iota) * (varphi - middle), "k--")
    ax.set(xlabel=r"$\varphi$", ylabel=r"$\theta$", ylim=(0, 2 * np.pi))
    figure.tight_layout()
    return figure, ax


def plot_b20(
    solution: NearAxisSolution, *, ax: Any = None, label: str | None = None, **plot_kwargs: Any
):
    """Plot the nonconstant second-order field-strength coefficient."""

    if solution.second_order is None:
        raise ValueError("B20 plotting requires an r2 or r3 solution.")
    plt = _matplotlib()
    if ax is None:
        figure, ax = plt.subplots(figsize=(6.0, 3.6))
    else:
        figure = ax.figure
    normalized_angle = np.asarray(solution.varphi * solution.inputs.axis.nfp / (2 * jnp.pi))
    defaults = {"linewidth": 2.0}
    defaults.update(plot_kwargs)
    scale = float(solution.R0[0]) ** 2 / float(solution.inputs.B0)
    ax.plot(normalized_angle, np.asarray(solution.B20_anomaly) * scale, label=label, **defaults)
    ax.set_xlabel("Boozer angle / field period")
    ax.set_ylabel(r"$(B_{20}-\langle B_{20}\rangle)\,R_0^2/B_0$")
    if label is not None:
        ax.legend()
    return figure, ax


def plot_field_jet_norms(
    result: PlasmaHessianData, *, axes: Any = None, B0: float = 1.0, R0: float = 1.0
):
    """Plot total, plasma and external field-jet norms in units of B0, B0/R0 and B0/R0**2."""

    plt = _matplotlib()
    if axes is None:
        figure, axes = plt.subplots(3, 1, figsize=(7.0, 7.5), sharex=True)
    else:
        axes = np.asarray(axes)
        if axes.shape != (3,):
            raise ValueError("axes must contain exactly three Matplotlib axes.")
        figure = axes[0].figure

    plasma_field = result.field.field.field
    external_field = result.field.external_field
    total_field = plasma_field + external_field
    plasma_gradient = result.field.gradient
    external_gradient = result.field.external_gradient
    total_gradient = plasma_gradient + external_gradient
    plasma_hessian = result.hessian
    external_hessian = result.external_hessian
    total_hessian = plasma_hessian + external_hessian
    samples = np.arange(total_field.shape[0]) / total_field.shape[0]

    tensors = (
        (total_field / B0, plasma_field / B0, external_field / B0, r"$|B|/B_0$"),
        (
            total_gradient * R0 / B0,
            plasma_gradient * R0 / B0,
            external_gradient * R0 / B0,
            r"$R_0|\nabla B|_F/B_0$",
        ),
        (
            total_hessian * R0**2 / B0,
            plasma_hessian * R0**2 / B0,
            external_hessian * R0**2 / B0,
            r"$R_0^2|\nabla\nabla B|_F/B_0$",
        ),
    )
    for axis, (total, plasma, external, ylabel) in zip(axes, tensors, strict=True):
        component_axes = tuple(range(1, total.ndim))
        axis.plot(
            samples,
            np.sqrt(np.sum(np.square(np.asarray(total)), axis=component_axes)),
            label="total",
        )
        axis.plot(
            samples,
            np.sqrt(np.sum(np.square(np.asarray(plasma)), axis=component_axes)),
            label="plasma",
        )
        axis.plot(
            samples,
            np.sqrt(np.sum(np.square(np.asarray(external)), axis=component_axes)),
            label="external",
        )
        axis.set_ylabel(ylabel)
    axes[-1].set_xlabel("axis sample / field period")
    axes[0].legend(ncol=3)
    figure.tight_layout()
    return figure, axes


def field_split_frenet_components(
    result: PlasmaHessianData, solution: NearAxisSolution
) -> jax.Array:
    """Return total/plasma/external field components in the Frenet frame.

    The result has shape ``(3, 3, nphi)``. The first index orders
    ``(total, plasma, external)`` and the second orders
    ``(tangent, normal, binormal)``.
    """

    plasma = result.field.field.field
    external = result.field.external_field
    fields = jnp.stack((plasma + external, plasma, external))
    frames = jnp.stack(
        (
            solution.geometry.tangent_cartesian,
            solution.geometry.normal_cartesian,
            solution.geometry.binormal_cartesian,
        )
    )
    return jnp.einsum("fpi,cpi->fcp", fields, frames)


def plot_field_split_components(
    result: PlasmaHessianData, solution: NearAxisSolution, *, axes: Any = None
):
    """Plot angle-dependent total/plasma/external Frenet field components."""

    plt = _matplotlib()
    if axes is None:
        figure, axes = plt.subplots(3, 1, figsize=(7.0, 7.2), sharex=True)
    else:
        axes = np.asarray(axes)
        if axes.shape != (3,):
            raise ValueError("axes must contain exactly three Matplotlib axes.")
        figure = axes[0].figure
    components = np.asarray(field_split_frenet_components(result, solution)) / float(
        solution.inputs.B0
    )
    angle = np.asarray(solution.varphi * solution.inputs.axis.nfp / (2 * jnp.pi))
    contributions = ("total", "plasma", "external")
    component_labels = (r"$B_t/B_0$", r"$B_n/B_0$", r"$B_b/B_0$")
    for component_index, (axis, ylabel) in enumerate(zip(axes, component_labels, strict=True)):
        for field_index, label in enumerate(contributions):
            axis.plot(angle, components[field_index, component_index], label=label)
        axis.set_ylabel(ylabel)
    axes[-1].set_xlabel("Boozer angle / field period")
    axes[0].legend(ncol=3)
    figure.tight_layout()
    return figure, axes


def set_axes_equal(ax, *data: Any) -> None:
    """Give a 3D axes equal physical scales: a common cube and a 1:1:1 box aspect.

    With ``data = (x, y, z)`` the cube is centred on the data's bounding box and its side is
    the largest data range; without data the current axis limits are used.
    """

    if data:
        bounds = [(float(np.min(v)), float(np.max(v))) for v in map(np.asarray, data)]
    else:
        bounds = [ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()]
    half = 0.5 * max(abs(upper - lower) for lower, upper in bounds)
    for setter, (lower, upper) in zip(
        (ax.set_xlim3d, ax.set_ylim3d, ax.set_zlim3d), bounds, strict=True
    ):
        middle = 0.5 * (lower + upper)
        setter(middle - half, middle + half)
    ax.set_box_aspect((1, 1, 1))


def plot_vmec_fit(fit: VmecFit, *, surface: int = -1):
    """Compare a :func:`nearax.from_vmec` fit with its equilibrium in six panels.

    Solid lines are the equilibrium, dashed lines the near-axis solution, and the gray line the
    mean of ``B20``. The titles give the rms deviation of the equilibrium from the constants of
    quasisymmetry, both values of ``iota``, and the rms difference of ``|B|`` at the radius
    ``fit.r[surface]``.
    """

    plt = _matplotlib()
    figure, axes = plt.subplots(2, 3, figsize=(12.0, 6.8), layout="constrained")
    figure.suptitle("solid: VMEC equilibrium, dashed: near-axis solution, gray: mean of $B_{20}$")
    q, B0 = fit.solution, float(fit.solution.B0)
    angle = np.asarray(q.varphi) * q.inputs.axis.nfp / (2 * np.pi)

    def compare(ax, *curves):
        for number, (label, values, constant) in enumerate(curves):
            ax.plot(angle, np.asarray(values), color=f"C{number}", label=label)
            constant = np.broadcast_to(np.asarray(constant), angle.shape)
            ax.plot(angle, constant, color=f"C{number}", linestyle="--")
        ax.set_xlabel("Boozer angle / field period")
        ax.legend()

    first = [100 * float(fit.deviation(name) / fit.mean("B1c")) for name in ("B1c", "B1s")]
    compare(axes[0, 0], (r"$B_{1c}$", fit.B1c, B0 * q.etabar), (r"$B_{1s}$", fit.B1s, 0.0))
    axes[0, 0].set(
        ylabel="T/m", title=f"rms / mean: $B_{{1c}}$ {first[0]:.2g} %, $B_{{1s}}$ {first[1]:.2g} %"
    )
    if q.second_order is not None:
        compare(axes[0, 1], (r"$B_{20}$", fit.B20, q.B20))
        compare(axes[0, 2], (r"$B_{2c}$", fit.B2c, q.B2c), (r"$B_{2s}$", fit.B2s, q.B2s))
    rms = {name: float(fit.deviation(name)) for name in ("B20", "B2c", "B2s")}
    axes[0, 1].axhline(float(fit.mean("B20")), color="0.6", linewidth=1)
    axes[0, 1].set(ylabel="T/m$^2$", title=f"$B_{{20}}$ rms {rms['B20']:.2g} T/m$^2$")
    axes[0, 2].set(
        ylabel="T/m$^2$",
        title=f"rms: $B_{{2c}}$ {rms['B2c']:.2g}, $B_{{2s}}$ {rms['B2s']:.2g} T/m$^2$",
    )

    compare(axes[1, 0], ("elongation", fit.elongation, q.elongation))
    axes[1, 0].set_title(rf"$\iota$: VMEC {float(fit.iota):.4f}, near axis {float(q.iota):.4f}")
    axis = evaluate_axis(fit.spectrum["axis"], q.phi)
    compare(axes[1, 1], ("$R - R_0$", axis.R - q.rc[0], q.R0 - q.rc[0]), ("$Z$", axis.Z, q.Z0))
    axes[1, 1].set(ylabel="axis [m]", title="magnetic axis")

    fields = [np.asarray(v) for v in fit.surface_field_strength(surface)]
    theta = np.arange(fields[0].shape[0]) / fields[0].shape[0]
    levels = np.linspace(fields[0].min(), fields[0].max(), 12)
    for values, style in zip(fields, ("solid", "dashed"), strict=True):
        axes[1, 2].contour(angle, theta, values, levels=levels, linestyles=style)
    error = 100 * np.sqrt(np.mean((fields[1] - fields[0]) ** 2)) / B0
    axes[1, 2].set(
        xlabel="Boozer angle / field period",
        ylabel=r"$\vartheta / 2\pi$",
        title=f"$|B|$ at r = {float(fit.r[surface]):.3g} m, rms {error:.2g} %",
    )
    return figure, axes
