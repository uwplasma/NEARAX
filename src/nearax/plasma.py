"""Surface-free plasma-current source and free-space field jets."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import permutations
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from nearax.models import NearAxisSolution
from nearax.second_order import MU0
from nearax.solvers import _largest
from nearax.spectral import periodic_antiderivative

ArrayLike = Any


def _positive_scalar(value: ArrayLike, *, name: str) -> jax.Array:
    """Return ``value`` as a scalar array; reject concrete non-positive values."""

    array = jnp.asarray(value)
    if array.ndim:
        raise ValueError(f"{name} must be a scalar.")
    try:
        if bool(array <= 0):
            raise ValueError(f"{name} must be positive.")
    except jax.errors.TracerBoolConversionError:
        pass
    return array


def _check_chi(chi: int) -> None:
    if chi not in (-1, 1):
        raise ValueError("chi must be +1 or -1.")


def enclosed_current_from_covariant(
    I2: ArrayLike, *, formal_radius: ArrayLike, chi: int
) -> jax.Array:
    """Convert covariant ``I2`` [T/m] to enclosed toroidal current [A] at radius ``a`` [m]."""

    radius = _positive_scalar(formal_radius, name="formal_radius")
    _check_chi(chi)
    return 2 * jnp.pi * chi * jnp.asarray(I2) * radius**2 / MU0


def covariant_current_from_enclosed(
    enclosed_current: ArrayLike, *, formal_radius: ArrayLike, chi: int
) -> jax.Array:
    """Convert enclosed toroidal current [A] to covariant ``I2`` [T/m] at radius ``a`` [m]."""

    radius = _positive_scalar(formal_radius, name="formal_radius")
    _check_chi(chi)
    return MU0 * jnp.asarray(enclosed_current) / (2 * jnp.pi * chi * radius**2)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class PlasmaCurrentSource:
    """Positive-volume current measure through quadratic radial order.

    The vector coefficients follow

    ``W / L = r * w1 + r**2 * (w2_cosine*cos(theta) + w2_sine*sin(theta))``.
    """

    formal_radius: jax.Array
    parallel_current_mu0: jax.Array
    enclosed_toroidal_current: jax.Array
    C2: jax.Array
    beta_1s: jax.Array
    w1: jax.Array
    wstar2_cosine: jax.Array
    wstar2_sine: jax.Array
    w2_cosine: jax.Array
    w2_sine: jax.Array
    axis_length_per_radian: jax.Array
    chi: int = field(metadata={"static": True})


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class PlasmaFieldData:
    """Matched on-axis free-space plasma field and error metadata.

    ``estimated_field_remainder`` is ``max|B_p| (a / L_*)**2 (1 + |log(a / L_*)|)`` with
    ``L_* = |G0| / B0``: an indicator of the omitted relative order, not a certified bound.
    """

    field: jax.Array
    regularized_axis_integral: jax.Array
    matched_axis_and_core: jax.Array
    second_order_shape_correction: jax.Array
    core_binormal_constant: jax.Array
    core_normal_constant: jax.Array
    maximum_matching_scale_error: jax.Array
    formal_radius_to_curvature_radius: jax.Array
    estimated_field_remainder: jax.Array
    current_source: PlasmaCurrentSource
    angular_resolution: int = field(metadata={"static": True})


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class PlasmaGradientData:
    """Local plasma gradient and external vacuum value/gradient target."""

    field: PlasmaFieldData
    gradient: jax.Array
    gradient_frenet: jax.Array
    external_field: jax.Array
    external_gradient: jax.Array
    external_gradient_frenet: jax.Array
    external_gradient_stf: jax.Array
    external_gradient_independent: jax.Array
    maximum_divergence: jax.Array
    maximum_ampere_error: jax.Array
    maximum_external_asymmetry: jax.Array
    maximum_external_trace: jax.Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class PlasmaHessianData:
    """Complete local plasma Hessian and external 3+5+7 vacuum target."""

    field: PlasmaGradientData
    hessian: jax.Array
    hessian_frenet: jax.Array
    external_hessian: jax.Array
    external_hessian_stf: jax.Array
    external_hessian_independent: jax.Array
    maximum_derivative_asymmetry: jax.Array
    maximum_external_symmetry_error: jax.Array
    maximum_external_trace: jax.Array
    estimated_hessian_remainder: jax.Array


def plasma_current_source(
    solution: NearAxisSolution, *, formal_radius: ArrayLike
) -> PlasmaCurrentSource:
    """Construct the exact positive-volume weighted source through ``O(r²)``."""

    if solution.qi is not None:
        raise NotImplementedError(
            "Plasma-current field is implemented for quasisymmetric solutions only."
        )
    if solution.second_order is None:
        raise ValueError("The plasma current source requires a second-order solution.")
    radius = _positive_scalar(formal_radius, name="formal_radius")
    inputs = solution.inputs
    geometry = solution.geometry
    chi = inputs.sG * inputs.spsi
    axis_length_per_radian = geometry.abs_G0_over_B0
    x = solution.X1c
    y = solution.Y1s
    y_sigma = solution.Y1c
    derivative = geometry.d_d_varphi
    current_density_mu0 = 2 * chi * inputs.I2
    C2 = solution.G2 + solution.N_helicity * inputs.I2

    cosine_tangent = -chi * inputs.spsi * inputs.B0 * solution.beta_1s
    cosine_normal = current_density_mu0 * (
        (derivative @ x) / axis_length_per_radian - geometry.torsion * y_sigma
    )
    cosine_binormal = (
        current_density_mu0
        * ((derivative @ y_sigma) / axis_length_per_radian + geometry.torsion * x)
        - 2 * chi * C2 * y / axis_length_per_radian
    )
    sine_normal = (
        -current_density_mu0 * geometry.torsion * y + 2 * chi * C2 * x / axis_length_per_radian
    )
    sine_binormal = (
        current_density_mu0 * (derivative @ y) / axis_length_per_radian
        + 2 * chi * C2 * y_sigma / axis_length_per_radian
    )

    tangent = geometry.tangent_cartesian
    normal = geometry.normal_cartesian
    binormal = geometry.binormal_cartesian
    w1 = current_density_mu0 * tangent
    wstar2_cosine = (
        cosine_tangent * tangent
        + cosine_normal[:, None] * normal
        + cosine_binormal[:, None] * binormal
    )
    wstar2_sine = sine_normal[:, None] * normal + sine_binormal[:, None] * binormal
    w2_cosine = wstar2_cosine - (current_density_mu0 * geometry.curvature * x)[:, None] * tangent
    return PlasmaCurrentSource(
        formal_radius=radius,
        parallel_current_mu0=current_density_mu0,
        enclosed_toroidal_current=2 * jnp.pi * chi * inputs.I2 * radius**2 / MU0,
        C2=C2,
        beta_1s=solution.beta_1s,
        w1=w1,
        wstar2_cosine=wstar2_cosine,
        wstar2_sine=wstar2_sine,
        w2_cosine=w2_cosine,
        w2_sine=wstar2_sine,
        axis_length_per_radian=axis_length_per_radian,
        chi=chi,
    )


def evaluate_weighted_current(
    source: PlasmaCurrentSource, radial_coordinate: ArrayLike, theta: ArrayLike
) -> jax.Array:
    """Evaluate ``W = chi * mu0 * J_r * J`` at all toroidal samples."""

    radial_coordinate, theta = jnp.broadcast_arrays(
        jnp.asarray(radial_coordinate), jnp.asarray(theta)
    )
    radial = radial_coordinate[..., None, None]
    cosine = jnp.cos(theta)[..., None, None]
    sine = jnp.sin(theta)[..., None, None]
    return source.axis_length_per_radian * (
        radial * source.w1 + radial**2 * (cosine * source.w2_cosine + sine * source.w2_sine)
    )


def arclength_boozer_angle(solution: NearAxisSolution) -> jax.Array:
    """Spectral arclength angle on the axis grid, used by the global axis integral.

    This is the periodic spectral antiderivative of ``d_varphi_d_phi`` with
    ``varphi(0) = 0``. Because ``d_varphi_d_phi`` has unit mean, the increment
    over one field period is exactly ``2*pi/nfp``. This matches
    ``geometry.varphi`` for constant-``B0`` solutions and pins the first node
    to ``0`` for shifted grids.
    """

    geometry = solution.geometry
    period = 2 * jnp.pi / solution.inputs.axis.nfp
    return periodic_antiderivative(geometry.d_varphi_d_phi, period=period)


def _full_torus_axis_samples(
    solution: NearAxisSolution,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Axis angle, position, unit tangent and quadrature weight over all field periods."""

    geometry = solution.geometry
    nfp = solution.inputs.axis.nfp
    period = 2 * jnp.pi / nfp
    shift = jnp.arange(nfp)[:, None] * period
    full_phi = (geometry.samples.phi[None, :] + shift).reshape(-1)
    full_varphi = (arclength_boozer_angle(solution)[None, :] + shift).reshape(-1)
    radius = jnp.tile(geometry.samples.R, nfp)
    height = jnp.tile(geometry.samples.Z, nfp)
    cosine, sine = jnp.cos(full_phi), jnp.sin(full_phi)
    position = jnp.stack((radius * cosine, radius * sine, height), axis=-1)
    t_R, t_phi, t_Z = jnp.tile(geometry.tangent_cylindrical, (nfp, 1)).T
    tangent = jnp.stack((t_R * cosine - t_phi * sine, t_R * sine + t_phi * cosine, t_Z), axis=-1)
    d_phi = period / solution.inputs.nphi
    weights = jnp.tile(geometry.d_varphi_d_phi * d_phi, nfp)
    return full_varphi, position, tangent, weights


def paired_axis_integrand(
    observation_position: ArrayLike,
    curvature: ArrayLike,
    binormal: ArrayLike,
    angle: ArrayLike,
    source_position: ArrayLike,
    source_tangent: ArrayLike,
    axis_length_per_radian: ArrayLike,
) -> jax.Array:
    """Bounded filament-minus-model integrand of the finite-part axis integral.

    ``observation_position``, ``curvature`` and ``binormal`` carry a leading
    observation axis; ``angle`` (source minus observation arclength angle),
    ``source_position`` and ``source_tangent`` carry observation and source
    axes. At ``angle = 0`` the value is ``0``, the mean of the two one-sided
    limits ``+-L*(dkappa/ds*b - kappa*tau*n)/3``.
    """

    displacement = observation_position[:, None, :] - source_position
    distance_squared = jnp.sum(displacement**2, axis=-1)
    sine_half = jnp.sin(0.5 * angle)
    coincident = jnp.abs(sine_half) < 16 * jnp.finfo(sine_half.dtype).eps
    safe_distance_squared = jnp.where(coincident, 1.0, distance_squared)
    safe_sine = jnp.where(coincident, 1.0, jnp.abs(sine_half))
    filament = (
        axis_length_per_radian
        * jnp.cross(source_tangent, displacement)
        / safe_distance_squared[..., None] ** 1.5
    )
    singular_model = curvature[:, None, None] * binormal[:, None, :] / (4 * safe_sine[..., None])
    return jnp.where(coincident[..., None], 0.0, filament - singular_model)


def regularized_axis_integral(solution: NearAxisSolution) -> jax.Array:
    """Evaluate the full-torus periodic finite-part integral in Eq. (136).

    The integral depends only on the axis geometry. Near the coincident node
    the bounded integrand of :func:`paired_axis_integrand` expands as
    ``c*sign(s) + a1*|s| + (smooth) + O(|s|**3)``. The coincident node is
    assigned ``0``, the mean of the one-sided limits, so the odd jump cancels
    in the symmetric grid sum. The ``a1*|s|`` kink gives the punctured
    trapezoidal rule a ``2*zeta(-1)*a1*h**2 = -a1*h**2/6`` error (generalized
    Euler--Maclaurin). ``a1*h**2`` is estimated from the four neighbouring
    weighted samples with the smooth ``h**2`` term eliminated, leaving an
    ``O(h**4)`` error. The angle is the spectral arclength angle of
    :func:`arclength_boozer_angle`.
    """

    if solution.qi is not None:
        raise NotImplementedError(
            "Plasma-current field is implemented for quasisymmetric solutions only."
        )
    source_varphi, source_position, source_tangent, weights = _full_torus_axis_samples(solution)
    nphi = solution.inputs.nphi
    geometry = solution.geometry
    integrand = paired_axis_integrand(
        geometry.position_cartesian,
        geometry.curvature,
        geometry.binormal_cartesian,
        source_varphi[None, :] - source_varphi[:nphi, None],
        source_position[None, :, :],
        source_tangent[None, :, :],
        geometry.abs_G0_over_B0,
    )
    weighted = weights[None, :, None] * integrand
    observation_index = jnp.arange(nphi)
    total = weighted.shape[1]

    def neighbour(offset):
        return weighted[observation_index, (observation_index + offset) % total]

    kink_correction = (4 * (neighbour(1) + neighbour(-1)) - (neighbour(2) + neighbour(-2))) / 24
    return jnp.sum(weighted, axis=1) + kink_correction


def _second_order_shape_correction(
    solution: NearAxisSolution, source: PlasmaCurrentSource, *, angular_resolution: int
) -> jax.Array:
    """``O(a**2)`` field of the section's second-order deformation, averaged over theta."""

    if type(angular_resolution) is not int or angular_resolution < 8:
        raise ValueError("angular_resolution must be an integer >= 8.")
    theta = 2 * jnp.pi * jnp.arange(angular_resolution) / angular_resolution
    cosine = jnp.cos(theta)[None, :, None]
    sine = jnp.sin(theta)[None, :, None]
    cosine2 = jnp.cos(2 * theta)[None, :, None]
    sine2 = jnp.sin(2 * theta)[None, :, None]
    geometry = solution.geometry
    tangent = geometry.tangent_cartesian[:, None, :]
    normal = geometry.normal_cartesian[:, None, :]
    binormal = geometry.binormal_cartesian[:, None, :]

    def column(values):
        return values[:, None, None]

    def second_harmonic(prefix):
        constant, cos2, sin2 = (getattr(solution, prefix + suffix) for suffix in ("20", "2c", "2s"))
        return column(constant) + column(cos2) * cosine2 + column(sin2) * sine2

    e = (
        column(solution.X1c) * cosine * normal
        + (column(solution.Y1s) * sine + column(solution.Y1c) * cosine) * binormal
    )
    X2, Y2, Z2 = (second_harmonic(prefix) for prefix in "XYZ")
    xi2 = X2 * normal + Y2 * binormal + Z2 * tangent
    w1 = source.w1[:, None, :]
    wstar2 = source.wstar2_cosine[:, None, :] * cosine + source.wstar2_sine[:, None, :] * sine
    E2 = jnp.sum(e**2, axis=-1, keepdims=True)
    integrand = (jnp.cross(w1, xi2) + jnp.cross(wstar2, e)) / E2 - 2 * jnp.sum(
        e * xi2, axis=-1, keepdims=True
    ) * jnp.cross(w1, e) / E2**2
    return -0.5 * source.formal_radius**2 * jnp.mean(integrand, axis=1)


def _core_constants(solution: NearAxisSolution, chi: int) -> tuple[jax.Array, jax.Array]:
    """Binormal and normal constants of the uniform elliptical core (``tr Q`` of the section)."""

    x = solution.X1c
    sigma = solution.sigma
    trace_Q = x**2 + (1 + sigma**2) / x**2
    core_binormal = -0.5 - 0.5 * jnp.log((trace_Q + 2) / 4) + (x**2 + 1) / (trace_Q + 2)
    core_normal = -chi * sigma / (trace_Q + 2)
    return core_binormal, core_normal


def _remainder_indicator(magnitude: jax.Array, radius: jax.Array, axis_scale: jax.Array):
    """``max|T| (a/L)**2 (1 + |log(a/L)|)``: an order-of-magnitude indicator, not a bound."""

    ratio = radius / axis_scale
    return jnp.max(magnitude) * ratio**2 * (1 + jnp.abs(jnp.log(ratio)))


def matched_plasma_field_kernel(
    solution: NearAxisSolution,
    source: PlasmaCurrentSource,
    regularized_integral: jax.Array,
    *,
    reference_length: ArrayLike,
) -> jax.Array:
    """Combine finite-part and local-core terms at an arbitrary matching length."""

    reference_length = _positive_scalar(reference_length, name="reference_length")
    geometry = solution.geometry
    axis_scale = geometry.abs_G0_over_B0
    core_binormal, core_normal = _core_constants(solution, source.chi)
    curvature_binormal = geometry.curvature[:, None] * geometry.binormal_cartesian
    finite_part = regularized_integral - curvature_binormal * jnp.log(
        reference_length / (4 * axis_scale)
    )
    return (
        finite_part
        + curvature_binormal
        * (jnp.log(2 * reference_length / source.formal_radius) + core_binormal[:, None])
        + (geometry.curvature * core_normal)[:, None] * geometry.normal_cartesian
    )


def plasma_field_on_axis(
    solution: NearAxisSolution, *, formal_radius: ArrayLike, angular_resolution: int = 128
) -> PlasmaFieldData:
    """Evaluate the matched leading on-axis free-space plasma field."""

    source = plasma_current_source(solution, formal_radius=formal_radius)
    regularized_integral = regularized_axis_integral(solution)
    axis_scale = solution.geometry.abs_G0_over_B0
    matched = matched_plasma_field_kernel(
        solution, source, regularized_integral, reference_length=4 * axis_scale
    )
    independent_matching_scale = matched_plasma_field_kernel(
        solution, source, regularized_integral, reference_length=7 * axis_scale
    )
    shape_correction = _second_order_shape_correction(
        solution, source, angular_resolution=angular_resolution
    )
    current_prefactor = source.parallel_current_mu0 * source.formal_radius**2 / 4
    field_value = current_prefactor * matched + shape_correction
    core_binormal, core_normal = _core_constants(solution, source.chi)
    # Scales the whole retained field, so the pressure-driven field at I2 == 0 is covered.
    estimated_remainder = _remainder_indicator(
        jnp.linalg.norm(field_value, axis=-1), source.formal_radius, axis_scale
    )
    return PlasmaFieldData(
        field=field_value,
        regularized_axis_integral=regularized_integral,
        matched_axis_and_core=matched,
        second_order_shape_correction=shape_correction,
        core_binormal_constant=core_binormal,
        core_normal_constant=core_normal,
        maximum_matching_scale_error=jnp.max(jnp.abs(matched - independent_matching_scale)),
        formal_radius_to_curvature_radius=source.formal_radius
        * jnp.max(solution.geometry.curvature),
        estimated_field_remainder=estimated_remainder,
        current_source=source,
        angular_resolution=angular_resolution,
    )


def project_symmetric_trace_free_rank2(tensor: ArrayLike) -> jax.Array:
    """Project final two axes onto symmetric trace-free rank-two tensors."""

    tensor = jnp.asarray(tensor)
    if tensor.shape[-2:] != (3, 3):
        raise ValueError("A rank-two Cartesian tensor must end in shape (3, 3).")
    symmetric = 0.5 * (tensor + jnp.swapaxes(tensor, -1, -2))
    trace = jnp.trace(symmetric, axis1=-2, axis2=-1)
    return symmetric - trace[..., None, None] * jnp.eye(3, dtype=tensor.dtype) / 3


_RANK2_PACKED = ((0, 0), (1, 1), (0, 1), (0, 2), (1, 2))
_RANK3_PACKED = ((0, 0, 0), (0, 0, 1), (0, 0, 2), (0, 1, 1), (0, 1, 2), (1, 1, 1), (1, 1, 2))
# The zz-pair entry each packed component is traced against (xyz is already trace free).
_RANK3_TRACE = ((0, 2, 2), (1, 2, 2), (2, 2, 2), (0, 2, 2), None, (1, 2, 2), (2, 2, 2))


def pack_symmetric_trace_free_rank2(tensor: ArrayLike) -> jax.Array:
    """Pack an STF matrix as ``(xx, yy, xy, xz, yz)``."""

    tensor = project_symmetric_trace_free_rank2(tensor)
    return jnp.stack([tensor[..., i, j] for i, j in _RANK2_PACKED], axis=-1)


def unpack_symmetric_trace_free_rank2(components: ArrayLike) -> jax.Array:
    """Unpack ``(xx, yy, xy, xz, yz)`` into an STF matrix."""

    components = jnp.asarray(components)
    if components.shape[-1:] != (5,):
        raise ValueError("STF rank-two components must end in length 5.")
    xx, yy, xy, xz, yz = jnp.moveaxis(components, -1, 0)
    return jnp.stack(
        (
            jnp.stack((xx, xy, xz), axis=-1),
            jnp.stack((xy, yy, yz), axis=-1),
            jnp.stack((xz, yz, -xx - yy), axis=-1),
        ),
        axis=-2,
    )


def elliptical_channel_gradient(
    x: ArrayLike,
    sigma: ArrayLike,
    *,
    parallel_current_mu0: ArrayLike,
    chi: int,
    frame: ArrayLike | None = None,
) -> jax.Array:
    """Leading gradient ``G[..., field, derivative]`` of a uniform elliptical current channel.

    ``x = X1c`` and ``sigma`` fix the section; ``parallel_current_mu0`` is ``mu0 j`` [T/m].
    Components are in the ``(t, n, b)`` frame, or rotated by ``frame`` (rows t, n, b).
    """

    _check_chi(chi)
    x = jnp.asarray(x)
    sigma = jnp.asarray(sigma)
    parallel_current_mu0 = jnp.asarray(parallel_current_mu0)
    trace_Q = x**2 + (1 + sigma**2) / x**2
    zero = jnp.zeros_like(x)
    field_first_frenet = (
        parallel_current_mu0[..., None, None]
        / (trace_Q + 2)[..., None, None]
        * jnp.stack(
            (
                jnp.stack((zero, zero, zero), axis=-1),
                jnp.stack((zero, chi * sigma, -(1 + x**2)), axis=-1),
                jnp.stack((zero, 1 + (1 + sigma**2) / x**2, -chi * sigma), axis=-1),
            ),
            axis=-2,
        )
    )
    if frame is None:
        return field_first_frenet
    frame = jnp.asarray(frame)
    if frame.shape[-2:] != (3, 3):
        raise ValueError("frame must end in shape (3, 3).")
    return jnp.einsum("...ai,...ab,...bj->...ij", frame, field_first_frenet, frame)


def _reject_asymmetric_zero_current(condition: jax.Array) -> None:
    """Reject concrete non-stellarator-symmetric zero-current inputs."""

    try:
        if bool(condition):
            raise ValueError(
                "The zero-current plasma gradient requires a stellarator-symmetric solution."
            )
    except jax.errors.TracerBoolConversionError:
        pass


def zero_current_gradient(
    solution: NearAxisSolution, plasma_field_frenet: ArrayLike, *, formal_radius: ArrayLike
) -> jax.Array:
    """Return the first nonzero, order-``a**2`` plasma gradient of the ``I2 = 0`` branch.

    The uniform-channel gradient is proportional to the on-axis current and vanishes
    here. Pressure-driven current away from the axis still produces a symmetric,
    trace-free gradient, fixed by the second-order shaping and the quadratic current
    harmonic. The result is field-component-first in the ``(t, n, b)`` frame and is
    only valid for a stellarator-symmetric solution with ``I2 = 0``.

    ``plasma_field_frenet`` holds the ``(t, n, b)`` components of the matched on-axis
    field, whose derivative along the axis is the tangential row.
    """

    if solution.qi is not None:
        raise NotImplementedError(
            "Plasma-current field is implemented for quasisymmetric solutions only."
        )
    if solution.second_order is None:
        raise ValueError("The zero-current gradient requires a second-order solution.")
    _reject_asymmetric_zero_current(solution.lasym)
    inputs, geometry, second = solution.inputs, solution.geometry, solution.second_order
    radius = _positive_scalar(formal_radius, name="formal_radius")
    sG, spsi = inputs.sG, inputs.spsi
    chi = sG * spsi
    axis_scale = geometry.abs_G0_over_B0
    pressure = MU0 * inputs.p2 / inputs.B0
    curvature, torsion = geometry.curvature, geometry.torsion
    x = solution.X1c
    sigma = solution.sigma
    d_ds = geometry.d_d_varphi / axis_scale
    x_s, sigma_s = d_ds @ x, d_ds @ sigma
    w = 1 + x**2 + 1j * chi * sigma
    w_s = 2 * x * x_s + 1j * chi * sigma_s

    zero_iota = solution.iotaN == 0
    safe_iotaN = jnp.where(zero_iota, 1.0, solution.iotaN)

    f_t = 4 * spsi * pressure * axis_scale * inputs.etabar * x / (safe_iotaN * w)
    f_n = 2j * sG * pressure * x**2 / w
    f_b = 2 * sG * pressure * (1 + 1j * chi * sigma) / w
    f_n_s = 2j * sG * pressure * (2 * x * x_s * w - x**2 * w_s) / w**2
    f_b_s = 2 * sG * pressure * (1j * chi * sigma_s * w - (1 + 1j * chi * sigma) * w_s) / w**2
    shape = second.X2c + chi * second.Y2s + 1j * (second.Y2c - chi * second.X2s)
    current_harmonic = 10 * inputs.etabar**2 - 8 * inputs.B2c / inputs.B0
    q_t = (
        x**2
        / (2 * w**2)
        * (
            spsi * pressure * (8 * second.Z2s - axis_scale / safe_iotaN * current_harmonic)
            + 8j * sG * pressure * second.Z2c
            - 4 * f_t * shape
        )
    )
    curved = curvature * x**2 * f_t / (4 * w)
    g_nn = radius**2 * (
        -(q_t + curvature * f_t / 4 + curved).imag
        - f_b_s.real / 2
        - torsion * (f_n.real + f_b.imag) / 2
    )
    g_nb = radius**2 * (
        f_n_s.real / 2 - torsion * f_b.real / 2 + torsion * f_n.imag / 2 - (q_t + curved).real
    )

    b_t, b_n, b_b = jnp.moveaxis(jnp.asarray(plasma_field_frenet), -1, 0)
    g_tt = d_ds @ b_t - curvature * b_n
    g_tn = d_ds @ b_n + curvature * b_t - torsion * b_b
    g_tb = d_ds @ b_b + torsion * b_n
    gradient = jnp.stack(
        (
            jnp.stack((g_tt, g_tn, g_tb), axis=-1),
            jnp.stack((g_tn, g_nn, g_nb), axis=-1),
            jnp.stack((g_tb, g_nb, -g_tt - g_nn), axis=-1),
        ),
        axis=-2,
    )
    invalid = zero_iota | solution.lasym
    return jnp.where(invalid, jnp.nan, gradient)


def plasma_gradient_on_axis(
    solution: NearAxisSolution, *, formal_radius: ArrayLike, angular_resolution: int = 128
) -> PlasmaGradientData:
    """Evaluate the local plasma gradient and subtract it from the total jet.

    For ``I2 != 0`` this is the leading uniform-channel gradient. For ``I2 == 0`` that
    term vanishes and the first nonzero, order-``a**2`` gradient is returned instead;
    that branch requires stellarator symmetry (``not solution.lasym``).

    The switch at exactly ``I2 == 0`` changes the retained order, so the gradient jumps by
    the order-``a**2`` term as ``I2 -> 0``. That jump is a truncation artefact, not physics:
    hold ``I2`` fixed when optimizing, and do not differentiate with respect to ``I2`` near
    zero. A uniform order-``a**2`` finite-current gradient needs higher-order equilibrium terms.
    """

    plasma_field = plasma_field_on_axis(
        solution, formal_radius=formal_radius, angular_resolution=angular_resolution
    )
    zero_current = jnp.asarray(solution.inputs.I2) == 0
    _reject_asymmetric_zero_current(zero_current & solution.lasym)
    x = solution.X1c
    sigma = solution.sigma
    frame = solution.geometry.frenet_frame
    gradient_frenet = elliptical_channel_gradient(
        x,
        sigma,
        parallel_current_mu0=plasma_field.current_source.parallel_current_mu0,
        chi=plasma_field.current_source.chi,
    )

    def _zero_current_branch(operand):
        sol, field, radius, _ = operand
        return zero_current_gradient(
            sol,
            jnp.einsum("...ai,...i->...a", sol.geometry.frenet_frame, field),
            formal_radius=radius,
        )

    # The two branches have different asymptotic orders, so they are selected, not summed.
    # Dispatch via lax.cond so I2 != 0 skips the I2 == 0 branch; zero_current_gradient also
    # uses double-where on iotaN so vmapped reverse-mode AD stays finite.
    gradient_frenet = jax.lax.cond(
        zero_current,
        _zero_current_branch,
        lambda operand: operand[3],
        (solution, plasma_field.field, jnp.asarray(formal_radius), gradient_frenet),
    )
    gradient = jnp.einsum("...ai,...ab,...bj->...ij", frame, gradient_frenet, frame)
    external_field = solution.B_axis - plasma_field.field
    external_gradient = solution.grad_B_axis - gradient
    external_gradient_frenet = jnp.einsum(
        "...ai,...ij,...bj->...ab", frame, external_gradient, frame
    )
    external_gradient_stf = project_symmetric_trace_free_rank2(external_gradient)
    plasma_divergence = jnp.trace(gradient, axis1=-2, axis2=-1)
    ampere = (
        gradient_frenet[:, 2, 1]
        - gradient_frenet[:, 1, 2]
        - plasma_field.current_source.parallel_current_mu0
    )
    external_asymmetry = external_gradient - jnp.swapaxes(external_gradient, -1, -2)
    external_trace = jnp.trace(external_gradient, axis1=-2, axis2=-1)
    return PlasmaGradientData(
        field=plasma_field,
        gradient=gradient,
        gradient_frenet=gradient_frenet,
        external_field=external_field,
        external_gradient=external_gradient,
        external_gradient_frenet=external_gradient_frenet,
        external_gradient_stf=external_gradient_stf,
        external_gradient_independent=pack_symmetric_trace_free_rank2(external_gradient),
        maximum_divergence=jnp.max(jnp.abs(plasma_divergence)),
        maximum_ampere_error=jnp.max(jnp.abs(ampere)),
        maximum_external_asymmetry=_largest(jnp.abs(external_asymmetry)),
        maximum_external_trace=jnp.max(jnp.abs(external_trace)),
    )


def _symmetrize_rank3(tensor: ArrayLike) -> jax.Array:
    """Symmetrize the final three axes of a Cartesian tensor."""

    tensor = jnp.asarray(tensor)
    if tensor.shape[-3:] != (3, 3, 3):
        raise ValueError("A rank-three Cartesian tensor must end in shape (3, 3, 3).")
    lead = tuple(range(tensor.ndim - 3))
    axes = (tuple(tensor.ndim - 3 + a for a in p) for p in permutations(range(3)))
    return sum(jnp.transpose(tensor, (*lead, *order)) for order in axes) / 6


def project_symmetric_trace_free_rank3(tensor: ArrayLike) -> jax.Array:
    """Project final three axes onto fully symmetric trace-free rank three."""

    tensor = jnp.asarray(tensor)
    symmetric = _symmetrize_rank3(tensor)
    trace = jnp.einsum("...iik->...k", symmetric)
    identity = jnp.eye(3, dtype=tensor.dtype)
    correction = (
        jnp.einsum("ij,...k->...ijk", identity, trace)
        + jnp.einsum("ik,...j->...ijk", identity, trace)
        + jnp.einsum("jk,...i->...ijk", identity, trace)
    ) / 5
    return symmetric - correction


def pack_symmetric_trace_free_rank3(tensor: ArrayLike) -> jax.Array:
    """Pack an STF rank-three tensor as seven Cartesian components."""

    tensor = project_symmetric_trace_free_rank3(tensor)
    return jnp.stack([tensor[..., i, j, k] for i, j, k in _RANK3_PACKED], axis=-1)


def _rank3_stf_basis(dtype: jnp.dtype) -> np.ndarray:
    """Symmetric trace-free basis tensor of each packed component."""

    basis = np.zeros((7, 3, 3, 3), dtype=dtype)
    for index, (component, trace) in enumerate(zip(_RANK3_PACKED, _RANK3_TRACE, strict=True)):
        for indices, value in ((component, 1), (trace, -1)) if trace else ((component, 1),):
            for permutation in set(permutations(indices)):
                basis[(index, *permutation)] = value
    return basis


def unpack_symmetric_trace_free_rank3(components: ArrayLike) -> jax.Array:
    """Unpack ``(xxx,xxy,xxz,xyy,xyz,yyy,yyz)`` into an STF tensor."""

    components = jnp.asarray(components)
    if components.shape[-1:] != (7,):
        raise ValueError("STF rank-three components must end in length 7.")
    return jnp.einsum("...a,aijk->...ijk", components, _rank3_stf_basis(components.dtype))


def _cubic_potential(alpha_n: ArrayLike, alpha_b: ArrayLike, h_c: jax.Array, h_s: jax.Array):
    """Cubic interior logarithmic potential of the affine density ``alpha_n*u + alpha_b*v``.

    Returns the coefficients of ``(u**3, u**2*v, u*v**2, v**3)`` on the last axis, where
    ``u`` and ``v`` are physical normal and binormal distances. Poisson's equation fixes
    two combinations and matching to the decaying exterior potential of the filled
    ellipse fixes the harmonic remainder. ``h_c`` and ``h_s`` are the two components of
    the second angular anisotropy of the ellipse, so nothing is diagonalized and the
    result stays differentiable through a circular section.
    """

    return (
        jnp.stack(
            (
                ((3 - 2 * h_c - h_c**2 + h_s**2) * alpha_n - 2 * h_s * (1 - h_c) * alpha_b) / 12,
                (2 * h_s * (1 + h_c) * alpha_n + (1 - 2 * h_c + h_c**2 - h_s**2) * alpha_b) / 4,
                ((1 + 2 * h_c + h_c**2 - h_s**2) * alpha_n + 2 * h_s * (1 - h_c) * alpha_b) / 4,
                (-2 * h_s * (1 + h_c) * alpha_n + (3 + 2 * h_c - h_c**2 + h_s**2) * alpha_b) / 12,
            ),
            axis=-1,
        )
        * jnp.pi
    )


def _transverse_plasma_hessian(
    solution: NearAxisSolution, source: PlasmaCurrentSource
) -> jax.Array:
    """Leading transverse plasma Hessian ``H[sample, alpha, beta, gamma]``.

    ``alpha`` and ``beta`` are normal/binormal displacement directions and ``gamma`` is
    the ``(t, n, b)`` field component. The cubic vector potential has three sources: the
    affine weighted current, the quadratic deformation of the section, and curvature.
    The last two are proportional to the on-axis current.
    """

    second, geometry = solution.second_order, solution.geometry
    chi, current, curvature = source.chi, source.parallel_current_mu0, geometry.curvature
    x = solution.X1c
    sigma = solution.sigma
    denominator = (1 + x**2) ** 2 + sigma**2
    h_c = (x**4 - 1 - sigma**2) / denominator
    h_s = -2 * chi * sigma * x**2 / denominator

    # Affine current c*cos + s*sin in physical distances, using q1 = u/x, q2 = v/y - sigma*u/x.
    frame = geometry.frenet_frame
    cosine = jnp.einsum("...ai,...i->...a", frame, source.wstar2_cosine)
    sine = jnp.einsum("...ai,...i->...a", frame, source.wstar2_sine)
    alpha_n = (cosine - sigma[:, None] * sine) / x[:, None]
    alpha_b = chi * x[:, None] * sine
    potential = -_cubic_potential(alpha_n, alpha_b, h_c[:, None], h_s[:, None]) / (2 * jnp.pi)

    shape_n = 2 / x**2 * (
        (1 + sigma**2) * second.X20 + (1 - sigma**2) * second.X2c - 2 * sigma * second.X2s
    ) + 2 * chi * (second.Y2s - sigma * second.Y20 + sigma * second.Y2c)
    shape_b = 2 * chi * (second.X2s - sigma * second.X20 + sigma * second.X2c) + 2 * x**2 * (
        second.Y20 - second.Y2c
    )
    first = second.X2c + sigma * second.X2s - chi * x**2 * second.Y2s
    other = chi * second.X2s - chi * sigma * second.X2c + x**2 * second.Y2c
    cubic_cosine = (1 + x**2) ** 3 - 3 * (1 + x**2) * sigma**2
    cubic_sine = 3 * (1 + x**2) ** 2 * sigma - sigma**3
    boundary = -4 * jnp.pi * x**2 / (3 * denominator**3)
    boundary_c = boundary * (first * cubic_cosine - chi * other * cubic_sine)
    boundary_s = boundary * (chi * first * cubic_sine + other * cubic_cosine)
    boundary_cubic = jnp.stack((boundary_c, 3 * boundary_s, -3 * boundary_c, -boundary_s), axis=-1)

    quadratic = (
        jnp.stack((1 + x**2 + sigma**2, -2 * chi * sigma * x**2, x**2 * (1 + x**2)), axis=-1)
        / denominator[:, None]
    )
    observation_cubic = jnp.pi * jnp.concatenate((quadratic, jnp.zeros_like(x)[:, None]), axis=-1)
    ones, zeros = jnp.ones_like(x), jnp.zeros_like(x)
    tangent_correction = (current * curvature / (4 * jnp.pi))[:, None] * (
        _cubic_potential(ones, zeros, h_c, h_s) - observation_cubic
    ) + current / (2 * jnp.pi) * (_cubic_potential(shape_n, shape_b, h_c, h_s) - boundary_cubic)
    a_t = potential[:, 0] + tangent_correction
    a_n, a_b = potential[:, 1], potential[:, 2]
    m = -current / 2 * quadratic  # Quadratic potential of the uniform current.

    # B_t = d_u A_b - d_v A_n,  B_n = d_v A_t,  B_b = kappa*A_t - d_u A_t, differentiated twice.
    nn = jnp.stack(
        (6 * a_b[:, 0] - 2 * a_n[:, 1], 2 * a_t[:, 1], 2 * curvature * m[:, 0] - 6 * a_t[:, 0]),
        axis=-1,
    )
    nb = jnp.stack(
        (2 * a_b[:, 1] - 2 * a_n[:, 2], 2 * a_t[:, 2], curvature * m[:, 1] - 2 * a_t[:, 1]), axis=-1
    )
    bb = jnp.stack(
        (2 * a_b[:, 2] - 6 * a_n[:, 3], 6 * a_t[:, 3], 2 * curvature * m[:, 2] - 2 * a_t[:, 2]),
        axis=-1,
    )
    return jnp.stack((jnp.stack((nn, nb), axis=1), jnp.stack((nb, bb), axis=1)), axis=1)


def _plasma_hessian_frenet(
    solution: NearAxisSolution, gradient_frenet: jax.Array, source: PlasmaCurrentSource
) -> jax.Array:
    transverse = _transverse_plasma_hessian(solution, source)
    frenet_derivative_first = jnp.zeros((solution.inputs.nphi, 3, 3, 3), dtype=transverse.dtype)
    frenet_derivative_first = frenet_derivative_first.at[:, 1:, 1:, :].set(transverse)

    derivative_first_gradient = jnp.swapaxes(gradient_frenet, -1, -2)
    derivative_along_axis = (
        jnp.einsum("nm,mab->nab", solution.geometry.d_d_varphi, derivative_first_gradient)
        / solution.geometry.abs_G0_over_B0
    )
    zeros = jnp.zeros_like(solution.geometry.curvature)
    connection = jnp.stack(
        (
            jnp.stack((zeros, solution.geometry.curvature, zeros), axis=-1),
            jnp.stack((-solution.geometry.curvature, zeros, solution.geometry.torsion), axis=-1),
            jnp.stack((zeros, -solution.geometry.torsion, zeros), axis=-1),
        ),
        axis=-2,
    )
    tangential = (
        derivative_along_axis
        - jnp.einsum("...ad,...dg->...ag", connection, derivative_first_gradient)
        - jnp.einsum("...ad,...gd->...ag", derivative_first_gradient, connection)
    )
    frenet_derivative_first = frenet_derivative_first.at[:, 0, :, :].set(tangential)
    frenet_derivative_first = frenet_derivative_first.at[:, :, 0, :].set(tangential)
    return jnp.transpose(frenet_derivative_first, (0, 3, 1, 2))


def plasma_hessian_on_axis(
    solution: NearAxisSolution, *, formal_radius: ArrayLike, angular_resolution: int = 128
) -> PlasmaHessianData:
    """Evaluate the complete local plasma Hessian and external vacuum jet."""

    gradient = plasma_gradient_on_axis(
        solution, formal_radius=formal_radius, angular_resolution=angular_resolution
    )
    # The tangential rows differentiate the LEADING gradient. Using the order-a**2
    # zero-current gradient here would mix asymptotic orders within one tensor and
    # break the symmetry of the external Hessian at that order.
    source = gradient.field.current_source
    leading_gradient_frenet = elliptical_channel_gradient(
        solution.X1c,
        solution.sigma,
        parallel_current_mu0=source.parallel_current_mu0,
        chi=source.chi,
    )
    hessian_frenet = _plasma_hessian_frenet(solution, leading_gradient_frenet, source)
    frame = solution.geometry.frenet_frame
    hessian = jnp.einsum("...gi,...gab,...aj,...bk->...ijk", frame, hessian_frenet, frame, frame)
    external_hessian = solution.grad_grad_B_axis - hessian
    external_symmetric = _symmetrize_rank3(external_hessian)
    external_stf = project_symmetric_trace_free_rank3(external_hessian)
    external_trace = jnp.einsum("...iik->...k", external_hessian)
    external_symmetry = external_hessian - external_symmetric
    derivative_asymmetry = hessian - jnp.swapaxes(hessian, -1, -2)
    remainder = _remainder_indicator(
        jnp.abs(hessian), source.formal_radius, solution.geometry.abs_G0_over_B0
    )
    return PlasmaHessianData(
        field=gradient,
        hessian=hessian,
        hessian_frenet=hessian_frenet,
        external_hessian=external_hessian,
        external_hessian_stf=external_stf,
        external_hessian_independent=pack_symmetric_trace_free_rank3(external_hessian),
        maximum_derivative_asymmetry=jnp.max(jnp.abs(derivative_asymmetry)),
        maximum_external_symmetry_error=jnp.max(jnp.abs(external_symmetry)),
        maximum_external_trace=jnp.max(jnp.abs(external_trace)),
        estimated_hessian_remainder=remainder,
    )
