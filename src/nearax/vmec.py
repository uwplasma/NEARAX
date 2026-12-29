"""Near-axis boundary surfaces, VMEC INDATA export, and the in-memory VMEX bridge.

VMEX is imported lazily, only when a VMEX function is called.
"""

from __future__ import annotations

import dataclasses
import importlib
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import partial
from math import isfinite
from pathlib import Path
from time import perf_counter
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from nearax.geometry import Axis
from nearax.models import NearAxisSolution
from nearax.second_order import MU0

ArrayLike = Any


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _is_integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class VmecBoundary:
    """Uniform-phi surface samples and VMEC Fourier coefficients.

    Coefficient arrays have shape ``(2 * ntor + 1, mpol + 1)``. The first
    index is ordered from toroidal mode ``-ntor`` through ``+ntor``.
    """

    R: jax.Array
    Z: jax.Array
    phi0: jax.Array
    RBC: jax.Array
    RBS: jax.Array
    ZBC: jax.Array
    ZBS: jax.Array
    maximum_toroidal_angle_residual: jax.Array
    toroidal_angle_tolerance: jax.Array
    toroidal_angle_converged: jax.Array
    maximum_R_reconstruction_error: jax.Array
    maximum_Z_reconstruction_error: jax.Array
    ntheta: int = field(metadata={"static": True})
    mpol: int = field(metadata={"static": True})
    ntor: int = field(metadata={"static": True})
    newton_iterations: int = field(metadata={"static": True})


@dataclass(frozen=True)
class VmecInputParameters:
    """Numerical controls written to a VMEC ``&INDATA`` namelist.

    Keep the last ``ftol_array`` entry near 1e-16: with looser tolerances the transform of a thin
    boundary is not converged and does not approach the near-axis value as ``r**2``. For a
    quasisymmetric case at r = 0.01, 1e-12 changes the transform by 1.4 % but takes a tenth of
    the time, so pass a looser ``ftol_array`` when that is enough.
    """

    delt: float = 0.9
    nstep: int = 200
    tcon0: float = 2.0
    ns_array: tuple[int, ...] = (15, 31, 61)
    ftol_array: tuple[float, ...] = (1.0e-12, 1.0e-14, 1.0e-16)
    niter_array: tuple[int, ...] = (5000, 10000, 30000)

    def __post_init__(self) -> None:
        lengths = {len(self.ns_array), len(self.ftol_array), len(self.niter_array)}
        _require(
            bool(self.ns_array) and len(lengths) == 1,
            "ns_array, ftol_array, and niter_array must be nonempty and aligned.",
        )
        _require(
            self.delt > 0 and self.nstep >= 1 and self.tcon0 > 0,
            "VMEC damping, step interval, and constraint factor must be positive.",
        )
        _require(min(self.ns_array) >= 3, "Every VMEC radial resolution must be at least 3.")
        _require(min(self.ftol_array) > 0, "Every VMEC force tolerance must be positive.")
        _require(min(self.niter_array) >= 1, "Every VMEC iteration limit must be positive.")


@dataclass(frozen=True)
class VmecExport:
    """Result of writing a diagnosed VMEC input file."""

    path: Path
    boundary: VmecBoundary
    phiedge: float
    curtor: float
    pressure_axis: float
    lasym: bool
    conversion_seconds: float


def _periodic_cubic_slopes(table: jax.Array) -> jax.Array:
    """Cell-scaled slopes ``h y'`` of the C2 periodic cubic spline on a uniform grid.

    C2 continuity requires ``d_{j-1} + 4 d_j + d_{j+1} = 3 (y_{j+1} - y_{j-1})``
    (de Boor, A Practical Guide to Splines, Ch. IV). Taking the DFT at
    ``omega = 2 pi k / n`` gives ``d_hat = 3 i sin(omega) / (2 + cos(omega)) y_hat``,
    which vanishes at DC and at the even-``n`` Nyquist mode ``omega = pi``.
    """

    nphi = table.shape[0]
    modes = jnp.arange(nphi // 2 + 1)
    omega = (2 * jnp.pi / nphi) * modes.astype(table.dtype)
    factor = jnp.where(2 * modes == nphi, 0.0, 3j * jnp.sin(omega) / (2.0 + jnp.cos(omega)))
    return jnp.fft.irfft(factor[:, None] * jnp.fft.rfft(table, axis=0), n=nphi, axis=0)


def _table_sampler(solution: NearAxisSolution, profiles: Mapping[str, jax.Array]):
    """Return ``phi0 -> lookup(name)`` for stacked one-period axis profiles.

    Quasisymmetric solutions use a C2 periodic cubic spline in Hermite form;
    quasi-isodynamic solutions keep the exact trigonometric interpolant.
    """

    index = {name: k for k, name in enumerate(profiles)}
    table = jnp.stack(tuple(profiles.values()), axis=-1)
    nphi, period = solution.inputs.nphi, 2 * jnp.pi / solution.inputs.axis.nfp
    phi_origin = solution.phi[0]
    if solution.qi is None:
        slope = _periodic_cubic_slopes(table)

        def evaluate(phi0: jax.Array) -> jax.Array:
            u = jnp.mod((phi0 - phi_origin) * (nphi / period), nphi)
            i = jnp.clip(jnp.floor(u).astype(jnp.int32), 0, nphi - 1)
            j, t = (i + 1) % nphi, (u - i)[..., None]
            y0, y1, d0, d1 = table[i], table[j], slope[i], slope[j]
            return y0 + t * (
                d0 + t * (3.0 * (y1 - y0) - 2.0 * d0 - d1 + t * (2.0 * (y0 - y1) + d0 + d1))
            )
    else:
        modes = jnp.arange(nphi // 2 + 1)  # odd, so there is no Nyquist mode
        spectra = jnp.fft.rfft(table, axis=0) * (jnp.where(modes == 0, 1.0, 2.0) / nphi)[:, None]
        k_phi = 2 * jnp.pi / period

        def evaluate(phi0: jax.Array) -> jax.Array:
            phase = jnp.exp(1j * (k_phi * (phi0 - phi_origin))[..., None] * modes)
            return jnp.real(phase @ spectra)

    def sample(phi0: jax.Array):
        values = evaluate(phi0)
        return lambda name: values[..., index[name]]

    return sample


def _displacement_profiles(solution: NearAxisSolution) -> dict[str, jax.Array]:
    names = [f"{c}{h}_untwisted" for c in "XY" for h in ("1c", "1s")]
    if solution.second_order is not None:
        names.extend(f"{c}{h}_untwisted" for c in "XYZ" for h in ("20", "2c", "2s"))
    if solution.third_order is not None:
        names.extend(f"{c}{h}_untwisted" for c in "XYZ" for h in ("3c1", "3s1", "3c3", "3s3"))
    return {name: getattr(solution, name) for name in names}


def _displacements(
    solution: NearAxisSolution, radius: ArrayLike, theta: ArrayLike, sample, *, by_name=False
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Sum the Frenet displacements ``(X, Y, Z)`` of every available order.

    ``sample`` maps a one-period array on ``solution.phi`` (or its attribute name when
    ``by_name`` is true) to the evaluation points; the untwisted coefficients are used,
    so theta is the poloidal angle of the Frenet frame.
    """

    cosine, sine = jnp.cos(theta), jnp.sin(theta)
    orders = [(1, (("1c", cosine), ("1s", sine)), "XY")]
    if solution.second_order is not None:
        orders.append(
            (2, (("20", 1.0), ("2c", jnp.cos(2 * theta)), ("2s", jnp.sin(2 * theta))), "XYZ")
        )
    if solution.third_order is not None:
        cosine3, sine3 = jnp.cos(3 * theta), jnp.sin(3 * theta)
        harmonics = (("3c1", cosine), ("3s1", sine), ("3c3", cosine3), ("3s3", sine3))
        orders.append((3, harmonics, "XYZ"))
    displacements = {}
    for power, harmonics, components in orders:
        for component in components:
            terms = [
                sample(k if by_name else getattr(solution, k)) * basis
                for name, basis in harmonics
                for k in (f"{component}{name}_untwisted",)
            ]
            term = radius**power * sum(terms[1:], terms[0])
            previous = displacements.get(component)
            displacements[component] = term if previous is None else previous + term
    X, Y = displacements["X"], displacements["Y"]
    return X, Y, displacements.get("Z", jnp.zeros_like(X))


def frenet_displacements(
    solution: NearAxisSolution, radius: jax.Array, theta: jax.Array, phi0: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Frenet displacements ``(X, Y, Z)`` [m] at radius ``r`` [m], angle ``theta`` and axis
    angle ``phi0``, including every order the solution carries."""

    lookup = _table_sampler(solution, _displacement_profiles(solution))(jnp.asarray(phi0))
    return _displacements(solution, jnp.asarray(radius), theta, lookup, by_name=True)


@partial(jax.jit, static_argnames=("ntheta", "newton_iterations"))
def uniform_cylindrical_surface(
    solution: NearAxisSolution, radius: ArrayLike, *, ntheta: int = 32, newton_iterations: int = 6
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Map a near-axis boundary to a uniform cylindrical-toroidal grid starting at 0."""

    radius = jnp.asarray(radius)
    theta = jnp.linspace(0, 2 * jnp.pi, ntheta, endpoint=False)[:, None]
    target_phi = jnp.broadcast_to(solution.phi - solution.phi[0], (ntheta, solution.inputs.nphi))
    n_cyl, b_cyl = solution.geometry.normal_cylindrical, solution.geometry.binormal_cylindrical
    t_cyl, has_Z = solution.geometry.tangent_cylindrical, solution.second_order is not None
    angle_profiles = {
        **_displacement_profiles(solution),
        "nR": n_cyl[:, 0],
        "nphi": n_cyl[:, 1],
        "bR": b_cyl[:, 0],
        "bphi": b_cyl[:, 1],
        "R0": solution.R0,
        **({"tR": t_cyl[:, 0], "tphi": t_cyl[:, 1]} if has_Z else {}),
    }
    z_profiles = {"nZ": n_cyl[:, 2], "bZ": b_cyl[:, 2], "Z0": solution.Z0}
    if has_Z:
        z_profiles["tZ"] = t_cyl[:, 2]
    sample_angle = _table_sampler(solution, angle_profiles)
    sample_z = _table_sampler(solution, z_profiles)

    def radial_and_angle(current_phi0: jax.Array):
        lookup = sample_angle(current_phi0)
        X, Y, Z = _displacements(solution, radius, theta, lookup, by_name=True)
        delta_R = X * lookup("nR") + Y * lookup("bR") + (Z * lookup("tR") if has_Z else 0)
        delta_phi = X * lookup("nphi") + Y * lookup("bphi") + (Z * lookup("tphi") if has_Z else 0)
        radial = lookup("R0") + delta_R
        return X, Y, Z, radial, delta_phi, current_phi0 + jnp.arctan2(delta_phi, radial)

    def newton_step(_iteration, current_phi0):
        cylindrical_phi, derivative = jax.jvp(
            lambda value: radial_and_angle(value)[5],
            (current_phi0,),
            (jnp.ones_like(current_phi0),),
        )
        derivative_floor = jnp.sqrt(jnp.finfo(current_phi0.dtype).eps)
        safe_derivative = jnp.where(
            jnp.abs(derivative) > derivative_floor,
            derivative,
            jnp.where(derivative >= 0, derivative_floor, -derivative_floor),
        )
        return current_phi0 - (cylindrical_phi - target_phi) / safe_derivative

    phi0 = jax.lax.fori_loop(0, newton_iterations, newton_step, target_phi)
    X, Y, Z, radial, delta_phi, cylindrical_phi = radial_and_angle(phi0)
    z_lookup = sample_z(phi0)
    delta_Z = X * z_lookup("nZ") + Y * z_lookup("bZ") + (Z * z_lookup("tZ") if has_Z else 0)
    R, cylindrical_Z = jnp.hypot(radial, delta_phi), z_lookup("Z0") + delta_Z
    return R, cylindrical_Z, phi0, jnp.max(jnp.abs(cylindrical_phi - target_phi))


def _fft_coefficients(values: jax.Array, mpol: int, ntor: int) -> tuple[jax.Array, jax.Array]:
    ntheta, nphi = values.shape
    spectrum = jnp.fft.fft2(values) / (ntheta * nphi)
    poloidal_modes = jnp.arange(mpol + 1)
    toroidal_modes = jnp.arange(-ntor, ntor + 1)
    selected = spectrum[poloidal_modes[None, :], jnp.mod(-toroidal_modes[:, None], nphi)]
    cosine = 2 * jnp.real(selected)
    sine = -2 * jnp.imag(selected)
    constant_index = ntor
    cosine = cosine.at[constant_index, 0].set(jnp.real(spectrum[0, 0]))
    sine = sine.at[constant_index, 0].set(0)
    cosine = cosine.at[:ntor, 0].set(0)
    sine = sine.at[:ntor, 0].set(0)
    return cosine, sine


def _reconstruct_surface(
    cosine_coefficients: jax.Array,
    sine_coefficients: jax.Array,
    *,
    ntheta: int,
    nphi: int,
    nfp: int,
    mpol: int,
    ntor: int,
) -> jax.Array:
    theta = jnp.linspace(0, 2 * jnp.pi, ntheta, endpoint=False)
    phi = jnp.linspace(0, 2 * jnp.pi / nfp, nphi, endpoint=False)
    poloidal_modes = jnp.arange(mpol + 1)
    toroidal_modes = jnp.arange(-ntor, ntor + 1)
    # Re((c - i s) exp(i (m theta - n nfp phi))) = c cos(...) + s sin(...).
    coefficients = cosine_coefficients - 1j * sine_coefficients
    poloidal_basis = jnp.exp(1j * theta[:, None] * poloidal_modes[None, :])
    toroidal_basis = jnp.exp(-1j * (toroidal_modes[:, None] * nfp) * phi[None, :])
    return jnp.real(poloidal_basis @ (coefficients.T @ toroidal_basis))


@partial(jax.jit, static_argnames=("ntheta", "mpol", "ntor", "newton_iterations"))
def vmec_boundary(
    solution: NearAxisSolution,
    radius: ArrayLike,
    *,
    ntheta: int = 40,
    mpol: int = 12,
    ntor: int = 14,
    newton_iterations: int = 6,
    toroidal_angle_tolerance: float = 0.0,
) -> VmecBoundary:
    """Return a uniformly sampled, FFT-projected VMEC boundary.

    A zero ``toroidal_angle_tolerance`` selects 100 machine epsilons
    for the active JAX dtype. The returned convergence flag is data, so this
    function remains JIT-compatible; :func:`to_vmec` turns a false flag into
    a hard failure before writing an input file.
    """

    R, Z, phi0, angle_residual = uniform_cylindrical_surface(
        solution, radius, ntheta=ntheta, newton_iterations=newton_iterations
    )
    RBC, RBS = _fft_coefficients(R, mpol, ntor)
    ZBC, ZBS = _fft_coefficients(Z, mpol, ntor)
    reconstructed_R, reconstructed_Z = (
        _reconstruct_surface(
            cosine,
            sine,
            ntheta=ntheta,
            nphi=solution.inputs.nphi,
            nfp=solution.inputs.axis.nfp,
            mpol=mpol,
            ntor=ntor,
        )
        for cosine, sine in ((RBC, RBS), (ZBC, ZBS))
    )
    requested_tolerance = jnp.asarray(toroidal_angle_tolerance, dtype=R.dtype)
    automatic_tolerance = 100 * jnp.finfo(R.dtype).eps
    angle_tolerance = jnp.where(requested_tolerance == 0, automatic_tolerance, requested_tolerance)
    return VmecBoundary(
        R=R,
        Z=Z,
        phi0=phi0,
        RBC=RBC,
        RBS=RBS,
        ZBC=ZBC,
        ZBS=ZBS,
        maximum_toroidal_angle_residual=angle_residual,
        toroidal_angle_tolerance=angle_tolerance,
        toroidal_angle_converged=angle_residual <= angle_tolerance,
        maximum_R_reconstruction_error=jnp.max(jnp.abs(reconstructed_R - R)),
        maximum_Z_reconstruction_error=jnp.max(jnp.abs(reconstructed_Z - Z)),
        ntheta=ntheta,
        mpol=mpol,
        ntor=ntor,
        newton_iterations=newton_iterations,
    )


@jax.jit
def _vmec_start_folds(boundary: VmecBoundary, axis: Axis) -> jax.Array:
    """Whether VMEC's first guess of the inner surfaces folds over.

    VMEC scales the boundary mode ``m`` with ``rho**m`` and moves the ``m = 0`` part from the
    axis with ``rho**2``. The Jacobian ``R_rho Z_theta - R_theta Z_rho`` must keep one sign.
    After a fold VMEC tries another axis, which helps in some cases only.
    """

    mpol, ntor = boundary.mpol, boundary.ntor
    ntheta, nphi = 4 * max(mpol, 16), 4 * max(ntor, axis.rc.size, 12)  # four points per period
    grid = dict(ntheta=ntheta, nphi=nphi, nfp=axis.nfp, mpol=mpol, ntor=ntor)
    modes = jnp.arange(mpol + 1)
    angle = jnp.arange(axis.rc.size)[:, None] * 2 * jnp.pi * jnp.arange(nphi) / nphi
    R_axis = axis.rc @ jnp.cos(angle) + axis.rs @ jnp.sin(angle)
    Z_axis = axis.zc @ jnp.cos(angle) + axis.zs @ jnp.sin(angle)

    def surface(rho):
        scale = rho ** jnp.where(modes == 0, 2, modes)
        R, Z = (
            _reconstruct_surface(scale * cosine, scale * sine, **grid) + (1 - rho**2) * center
            for cosine, sine, center in (
                (boundary.RBC, boundary.RBS, R_axis),
                (boundary.ZBC, boundary.ZBS, Z_axis),
            )
        )
        R_theta, Z_theta = (
            _reconstruct_surface(modes * scale * sine, -modes * scale * cosine, **grid)
            for cosine, sine in ((boundary.RBC, boundary.RBS), (boundary.ZBC, boundary.ZBS))
        )
        return (R, Z), (R_theta, Z_theta)

    def jacobian(rho):
        _, (R_rho, Z_rho), (R_theta, Z_theta) = jax.jvp(
            surface, (rho,), (jnp.ones_like(rho),), has_aux=True
        )
        return R_rho * Z_theta - R_theta * Z_rho

    values = jax.vmap(jacobian)(jnp.linspace(0.05, 1, 20))
    return jnp.min(values) * jnp.max(values) <= 0


def _warn_if_radius_too_large(
    solution: NearAxisSolution, boundary: VmecBoundary, radius: float, **resolution: int
) -> None:
    """Say which limit applies: the expansion's own or that of VMEC's first guess.

    The bisection finds one smaller radius without a detected fold, not the largest one.
    """

    if solution.second_order is not None and radius >= float(solution.r_singularity):
        warnings.warn(
            f"r = {radius:.3g} is at or above r_singularity = {float(solution.r_singularity):.3g}, "
            "where the surfaces of the near-axis expansion touch.",
            stacklevel=3,
        )
        return
    axis = solution.inputs.axis
    if not _vmec_start_folds(boundary, axis):
        return
    low, high = 0.0, radius
    for _ in range(7):
        middle = (low + high) / 2
        if _vmec_start_folds(vmec_boundary(solution, middle, **resolution), axis):
            high = middle
        else:
            low = middle
    free = f"No fold was detected at r = {low:.3g}." if low else "Smaller radii tried fold too."
    warnings.warn(
        f"VMEC may not start or converge at r = {radius:.3g}: its first guess, the boundary "
        "scaled to the axis, folds over. This is a limit of VMEC's start, not of the expansion. "
        + free,
        stacklevel=3,
    )


def _validated_resolution(
    solution: NearAxisSolution, *, ntheta: int, mpol: int, ntor: int, newton_iterations: int
) -> None:
    _require(
        all(_is_integer(value) for value in (ntheta, mpol, ntor, newton_iterations)),
        "VMEC conversion resolutions must be integers.",
    )
    _require(ntheta >= 2 * (mpol + 1), "ntheta must be at least 2 * (mpol + 1).")
    _require(
        mpol >= 1 and ntor >= 0 and newton_iterations >= 1,
        "mpol and Newton iterations must be positive; ntor must be nonnegative.",
    )
    _require(
        2 * ntor + 1 <= solution.inputs.nphi, "The solution nphi must be at least 2 * ntor + 1."
    )


def _near_axis_profiles(inputs: Any, radius: Any) -> tuple[Any, Any, Any]:
    """VMEC ``(AM[0], PHIEDGE, CURTOR)`` of the near-axis solution at boundary radius ``r``.

    Pressure ``p = p0 (1 - s)`` with ``p0 = -p2 r**2``; ``PHIEDGE = pi r**2 B0``; the enclosed
    toroidal current is ``2 pi spsi I2 r**2 / mu0``, signed relative to that flux (all SI).
    """

    return (
        -inputs.p2 * radius**2,
        jnp.pi * radius**2 * inputs.B0,
        2 * jnp.pi * inputs.spsi * inputs.I2 * radius**2 / MU0,
    )


def _input_parameters(
    parameters: VmecInputParameters | Mapping[str, Any] | None,
) -> VmecInputParameters:
    if parameters is None:
        return VmecInputParameters()
    if isinstance(parameters, VmecInputParameters):
        return parameters
    allowed = set(VmecInputParameters.__dataclass_fields__)
    unknown = set(parameters) - allowed
    if unknown:
        names = ", ".join(sorted(unknown))
        raise ValueError(f"Unknown VMEC input parameter(s): {names}.")
    converted = dict(parameters)
    for name in ("ns_array", "ftol_array", "niter_array"):
        if name in converted:
            converted[name] = tuple(converted[name])
    return VmecInputParameters(**converted)


def _format_sequence(values: Any, integer: bool = False) -> str:
    return ", ".join(str(int(v)) if integer else f"{float(v):.16e}" for v in values)


def _written_boundary(
    boundary: VmecBoundary, *, lasym: bool, tolerance: float, nfp: int
) -> tuple[VmecBoundary, list[str]]:
    """Apply the file's mode selection once for the text and the reconstruction errors."""
    raw = np.stack(jax.device_get((boundary.RBC, boundary.RBS, boundary.ZBC, boundary.ZBS)))
    if not lasym:
        raw[1:3] = 0
    # A surviving mode is written in full, including its subthreshold partners.
    keep = np.any(np.abs(raw) > tolerance, axis=0)
    raw[:, ~keep] = 0
    RBC, RBS, ZBC, ZBS = raw
    lines: list[str] = []
    for m, index in np.argwhere(keep.T):
        n = index - boundary.ntor
        lines.append(
            f"  RBC({n:03d},{m:03d}) = {RBC[index, m]:+.16e},"
            f" ZBS({n:03d},{m:03d}) = {ZBS[index, m]:+.16e}"
        )
        if lasym:
            lines.append(
                f"  RBS({n:03d},{m:03d}) = {RBS[index, m]:+.16e},"
                f" ZBC({n:03d},{m:03d}) = {ZBC[index, m]:+.16e}"
            )

    def error(grid, cosine, sine):
        fit = _reconstruct_surface(
            cosine,
            sine,
            ntheta=boundary.ntheta,
            nphi=grid.shape[1],
            nfp=nfp,
            mpol=boundary.mpol,
            ntor=boundary.ntor,
        )
        return jnp.max(jnp.abs(grid - fit))

    rc, rs, zc, zs = map(jnp.asarray, raw)
    return dataclasses.replace(
        boundary,
        RBC=rc,
        RBS=rs,
        ZBC=zc,
        ZBS=zs,
        maximum_R_reconstruction_error=error(boundary.R, rc, rs),
        maximum_Z_reconstruction_error=error(boundary.Z, zc, zs),
    ), lines


def to_vmec(
    solution: NearAxisSolution,
    filename: str | Path,
    *,
    r: float = 0.1,
    parameters: VmecInputParameters | Mapping[str, Any] | None = None,
    ntheta: int = 40,
    mpol: int = 12,
    ntor: int = 14,
    ntor_max: int = 14,
    newton_iterations: int = 6,
    toroidal_angle_tolerance: float = 0.0,
    coefficient_tolerance: float = 1.0e-14,
) -> VmecExport:
    """Write a VMEC fixed-boundary input and return conversion diagnostics.

    ``mpol`` is the highest poloidal index written, so the namelist has ``MPOL = mpol + 1``:
    VMEC retains ``m < MPOL``. (pyQSC writes ``MPOL = mpol`` and so drops its ``m = mpol`` row.)
    Compare an equilibrium with the near-axis solution only at force residuals near 1e-16, the
    default of :class:`VmecInputParameters`; ``parameters`` accepts looser, faster values.
    """

    radius = float(r)
    _require(isfinite(radius) and radius > 0, "r must be positive and finite.")
    _require(_is_integer(ntor_max) and ntor_max >= 0, "ntor_max must be a nonnegative integer.")
    for name, value in (
        ("toroidal_angle_tolerance", toroidal_angle_tolerance),
        ("coefficient_tolerance", coefficient_tolerance),
    ):
        _require(isfinite(value) and value >= 0, f"{name} must be nonnegative and finite.")
    effective_ntor = min(ntor, ntor_max)
    _validated_resolution(
        solution, ntheta=ntheta, mpol=mpol, ntor=effective_ntor, newton_iterations=newton_iterations
    )
    controls = _input_parameters(parameters)

    start = perf_counter()
    boundary = vmec_boundary(
        solution,
        radius,
        ntheta=ntheta,
        mpol=mpol,
        ntor=effective_ntor,
        newton_iterations=newton_iterations,
        toroidal_angle_tolerance=toroidal_angle_tolerance,
    )
    jax.tree.map(lambda value: value.block_until_ready(), boundary)
    if not bool(boundary.toroidal_angle_converged):
        residual = float(boundary.maximum_toroidal_angle_residual)
        tolerance = float(boundary.toroidal_angle_tolerance)
        raise RuntimeError(
            "The near-axis surface could not be represented on a uniform "
            "cylindrical-toroidal grid: the maximum angle residual "
            f"{residual:.6e} exceeds {tolerance:.6e}. Reduce r or increase "
            "newton_iterations; no VMEC input was written."
        )

    _warn_if_radius_too_large(
        solution, boundary, radius, ntheta=ntheta, mpol=mpol, ntor=effective_ntor
    )
    lasym = _is_asymmetric(boundary, solution, tolerance=coefficient_tolerance)
    inputs = solution.inputs
    axis = inputs.axis
    if not lasym:
        _warn_if_dropped_asymmetry(boundary, nfp=axis.nfp, radius=radius)
    boundary, coefficient_lines = _written_boundary(
        boundary, lasym=lasym, tolerance=coefficient_tolerance, nfp=axis.nfp
    )
    jax.block_until_ready(boundary)
    conversion_seconds = perf_counter() - start
    pressure_axis, phiedge, curtor = map(float, _near_axis_profiles(inputs, radius))
    if solution.qi is None:
        shape = f"etabar = {float(inputs.etabar):.16e}"
    else:
        shape = f"omn_method = {inputs.omn_method}"
    lines = [
        "! Generated deterministically by NEARAX.",
        f"! Near-axis radius r = {radius:.16e}; {shape}.",
        (
            f"! nphi = {inputs.nphi}; order = r{inputs.order}; ntheta = {ntheta};"
            f" highest poloidal index = {mpol}; ntor = {effective_ntor}."
        ),
        (
            "! Conversion diagnostics:"
            f" max_phi_residual = {float(boundary.maximum_toroidal_angle_residual):.6e};"
            f" phi_tolerance = {float(boundary.toroidal_angle_tolerance):.6e};"
            " phi_converged = true;"
            f" max_R_error = {float(boundary.maximum_R_reconstruction_error):.6e};"
            f" max_Z_error = {float(boundary.maximum_Z_reconstruction_error):.6e}."
        ),
        "&INDATA",
        f"  DELT = {controls.delt:.16e}",
        f"  NSTEP = {controls.nstep}",
        f"  TCON0 = {controls.tcon0:.16e}",
        f"  NS_ARRAY = {_format_sequence(controls.ns_array, integer=True)}",
        f"  FTOL_ARRAY = {_format_sequence(controls.ftol_array)}",
        f"  NITER_ARRAY = {_format_sequence(controls.niter_array, integer=True)}",
        f"  LASYM = {'T' if lasym else 'F'}",
        "  LFREEB = F",
        f"  NFP = {axis.nfp}",
        f"  MPOL = {mpol + 1}",  # VMEC keeps m < MPOL; the boundary includes m = mpol.
        f"  NTOR = {effective_ntor}",
        f"  PHIEDGE = {phiedge:.16e}",
        "  PRES_SCALE = 1.0000000000000000e+00",
        "  PMASS_TYPE = 'power_series'",
        f"  AM = {pressure_axis:.16e}, {-pressure_axis:.16e}",
        f"  CURTOR = {curtor:.16e}",
        "  NCURR = 1",
        "  PCURR_TYPE = 'power_series'",
        "  AC = 1.0000000000000000e+00",
        f"  RAXIS_CC = {_format_sequence(axis.rc)}",
        f"  RAXIS_CS = {_format_sequence(-axis.rs)}",
        f"  ZAXIS_CC = {_format_sequence(axis.zc)}",
        f"  ZAXIS_CS = {_format_sequence(-axis.zs)}",
        "! Boundary coefficients",
    ]
    lines.extend(coefficient_lines)
    lines.append("/")
    output_path = Path(filename)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return VmecExport(
        path=output_path,
        boundary=boundary,
        phiedge=phiedge,
        curtor=curtor,
        pressure_axis=pressure_axis,
        lasym=lasym,
        conversion_seconds=conversion_seconds,
    )


VMEX_VALIDATED_COMMIT = "2a40d7566be083070ea3ea534fa5d1fc44ad733a"


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class VmexRadialQuantities:
    """Differentiable radial and scalar quantities from a converged VMEX state.

    ``iota_vmec`` has VMEC's sign, for left-handed flux coordinates. ``iota`` has the
    sign of the near-axis solution, ``-sG * spsi * iota_vmec``.
    """

    s: jax.Array
    iota: jax.Array
    iota_vmec: jax.Array
    qs_surfaces: jax.Array
    quasisymmetry: jax.Array
    magnetic_well: jax.Array
    aspect: jax.Array
    volume: jax.Array
    magnetic_energy: jax.Array
    thermal_energy: jax.Array


@dataclass(frozen=True)
class VmexEquilibrium:
    """A VMEX implicit solution together with user-facing radial quantities."""

    solution: Any
    quantities: VmexRadialQuantities


@dataclass(frozen=True)
class VmexProblem:
    """Reusable static VMEX problem and its differentiable parameter pytree."""

    input: Any
    parameters: Any
    boundary: VmecBoundary
    radius: float
    qs_surfaces: tuple[float, ...]
    helicity_m: int
    helicity_n: int
    handedness: int  # sG * spsi of the solution, the sign of its Boozer Jacobian
    reference_helicity: int | None  # solution.helicity if qs_surfaces use the default helicity_n
    ntheta: int
    mpol: int
    ntor: int
    newton_iterations: int
    toroidal_angle_tolerance: float
    ftol: float
    max_iterations: int
    adjoint_tol: float
    multigrid: bool
    device: Any
    vmex_version: str
    validated_commit: str = VMEX_VALIDATED_COMMIT

    @property
    def finite_beta(self) -> bool:
        """Whether the static reference input has a nonzero pressure profile."""

        return bool(np.any(np.asarray(self.input.am)))

    def parameters_for(self, solution: NearAxisSolution, *, radius: Any | None = None) -> Any:
        """Map another near-axis solution into this problem's parameter pytree."""

        return vmex_parameters_from_solution(self, solution, radius=radius)

    def quantities(self, parameters: Any | None = None) -> VmexRadialQuantities:
        """Solve and return differentiable radial quantities."""

        return vmex_radial_quantities(self, parameters)

    def solve(self, parameters: Any | None = None) -> VmexEquilibrium:
        """Solve the fixed-boundary equilibrium and retain the raw VMEX result."""

        return solve_vmex(self, parameters)


def _import_vmex():
    try:
        module = importlib.import_module("vmex")
    except ImportError as error:
        raise ImportError(
            "The differentiable equilibrium interface requires VMEX. Install it with "
            "'python -m pip install vmex'."
        ) from error
    missing = tuple(
        name for name in ("VmecInput", "implicit", "optimize") if not hasattr(module, name)
    )
    if missing:
        names = ", ".join(missing)
        raise ImportError(f"The installed VMEX does not provide the required public API: {names}.")
    return module


def _validated_surfaces(surfaces: Any) -> tuple[float, ...]:
    values = tuple(float(value) for value in surfaces)
    _require(
        all(np.isfinite(value) and 0 < value <= 1 for value in values),
        "Every VMEX quasisymmetry surface must satisfy 0 < s <= 1.",
    )
    _require(
        all(right > left for left, right in zip(values, values[1:], strict=False)),
        "VMEX quasisymmetry surfaces must be strictly increasing.",
    )
    return values


def _validated_radial_controls(
    ns_array: Any, ftol_array: Any | None, *, ftol: float, max_iterations: int
) -> tuple[tuple[int, ...], tuple[float, ...], tuple[int, ...]]:
    ns = tuple(int(value) for value in ns_array)
    _require(
        bool(ns) and min(ns) >= 3,
        "ns_array must be nonempty and every radial resolution must be >= 3.",
    )
    _require(
        all(right > left for left, right in zip(ns, ns[1:], strict=False)),
        "ns_array must be strictly increasing.",
    )
    _require(np.isfinite(ftol) and ftol > 0, "ftol must be positive and finite.")
    _require(
        _is_integer(max_iterations) and max_iterations >= 1,
        "max_iterations must be a positive integer.",
    )
    if ftol_array is not None:
        tolerances = tuple(float(value) for value in ftol_array)
    elif len(ns) == 1:
        tolerances = (float(ftol),)
    else:  # Geometric ladder from max(ftol, 1e-8) down to ftol.
        tolerances = tuple(float(v) for v in np.geomspace(max(float(ftol), 1.0e-8), ftol, len(ns)))
    _require(
        len(tolerances) == len(ns) and all(np.isfinite(v) and v > 0 for v in tolerances),
        "ftol_array must contain one positive finite value per ns_array stage.",
    )
    return ns, tolerances, (int(max_iterations),) * len(ns)


_VMEX_ASYMMETRY_TOLERANCE = 1.0e-13
_DROPPED_ASYMMETRY_RELATIVE_LIMIT = 1.0e-6


def _warn_if_dropped_asymmetry(
    boundary: VmecBoundary, *, nfp: int, radius: float, stacklevel: int = 3
) -> None:
    """Warn on concrete exports when symmetric projection drops surface > 1e-6 * r."""

    zeros = jnp.zeros_like(boundary.RBC)
    grid = dict(
        ntheta=boundary.ntheta,
        nphi=boundary.R.shape[1],
        nfp=nfp,
        mpol=boundary.mpol,
        ntor=boundary.ntor,
    )
    dropped_R = _reconstruct_surface(zeros, boundary.RBS, **grid)
    dropped_Z = _reconstruct_surface(boundary.ZBC, zeros, **grid)
    dropped = jnp.maximum(jnp.max(jnp.abs(dropped_R)), jnp.max(jnp.abs(dropped_Z)))
    if _concrete_bool(dropped > _DROPPED_ASYMMETRY_RELATIVE_LIMIT * radius) is True:
        amplitude = float(dropped)
        warnings.warn(
            "Dropped asymmetric boundary harmonics (RBS/ZBC) under lasym=False have maximum "
            f"surface amplitude {amplitude:.3e} m ({amplitude / radius:.2e} * r > "
            f"{_DROPPED_ASYMMETRY_RELATIVE_LIMIT:.0e} * r); increase nphi to better resolve "
            "the boundary.",
            stacklevel=stacklevel,
        )


def _boundary_is_asymmetric(
    boundary: VmecBoundary, solution: NearAxisSolution, tolerance: float
) -> jax.Array:
    """Traceable LASYM rule shared by VMEC/VMEX export and parameter remapping.

    Returns ``False`` whenever the axis and second-order inputs are stellarator
    symmetric, so FFT round-off or shifted-grid aliasing in ``RBS``/``ZBC`` never
    switches on ``LASYM``. Otherwise compares ``max(|RBS|, |ZBC|)`` against ``tolerance``.
    """

    inputs = solution.inputs
    asymmetric_inputs = (
        jnp.any(inputs.axis.rs != 0)
        | jnp.any(inputs.axis.zc != 0)
        | (inputs.sigma0 != 0)
        | (inputs.B2s != 0)
    )
    largest = jnp.maximum(jnp.max(jnp.abs(boundary.RBS)), jnp.max(jnp.abs(boundary.ZBC)))
    return asymmetric_inputs & (largest > tolerance)


def _is_asymmetric(boundary: VmecBoundary, solution: NearAxisSolution, tolerance: float) -> bool:
    """Concrete LASYM predicate for writing VMEC/VMEX inputs."""

    return bool(_boundary_is_asymmetric(boundary, solution, tolerance))


def _concrete_bool(flag: jax.Array) -> bool | None:
    try:
        return bool(flag)
    except jax.errors.TracerBoolConversionError:
        return None


def _require_converged_boundary(boundary: VmecBoundary) -> None:
    """Reject concrete failures while remaining usable inside JAX tracing."""

    if _concrete_bool(boundary.toroidal_angle_converged) is False:
        raise RuntimeError(
            "The VMEX boundary angle inversion did not converge. Reduce r or "
            "increase newton_iterations before solving the radial equilibrium."
        )


def _parameters_from_boundary(
    problem: VmexProblem,
    solution: NearAxisSolution,
    boundary: VmecBoundary,
    selected_radius: Any,
    *,
    valid: jax.Array,
) -> Any:
    symmetric = not bool(problem.input.lasym)
    coefficients = {
        name.lower(): jnp.where(
            valid,
            jnp.zeros_like(getattr(boundary, name))
            if symmetric and name in ("RBS", "ZBC")
            else getattr(boundary, name),
            jnp.nan,
        )
        for name in ("RBC", "RBS", "ZBC", "ZBS")
    }
    pressure_axis, phiedge, curtor = _near_axis_profiles(
        solution.inputs, jnp.asarray(selected_radius)
    )
    am = jnp.zeros_like(problem.parameters.am).at[0].set(pressure_axis)
    if am.shape[0] > 1:
        am = am.at[1].set(-pressure_axis)
    return dataclasses.replace(
        problem.parameters,
        **coefficients,
        phiedge=phiedge,
        curtor=curtor,
        pres_scale=jnp.asarray(1.0, dtype=phiedge.dtype),
        am=am,
        ac=jnp.zeros_like(problem.parameters.ac).at[0].set(1.0),
    )


def vmex_parameters_from_solution(
    problem: VmexProblem, solution: NearAxisSolution, *, radius: Any | None = None
) -> Any:
    """Traceably map a near-axis boundary and profiles to VMEX parameters.

    The problem fixes discrete resolution, topology, and solver controls.
    Boundary coefficients, toroidal flux, pressure, and enclosed current
    remain JAX values, so gradients can propagate from a newly constructed
    :class:`NearAxisSolution` through VMEX's converged fixed point.
    """

    if solution.inputs.axis.nfp != problem.input.nfp:
        raise ValueError("The new solution must have the problem's number of field periods.")
    _require(
        2 * problem.ntor + 1 <= solution.inputs.nphi,
        "The solution nphi must be at least 2 * ntor + 1.",
    )
    handedness = solution.inputs.sG * solution.inputs.spsi
    _require(
        handedness == problem.handedness,
        "The new solution must have the problem's handedness (sG * spsi).",
    )
    expected = problem.reference_helicity
    helicity_matches = expected is None or solution.helicity == expected
    if _concrete_bool(helicity_matches) is False:
        raise ValueError(
            "The new solution must have the problem's reference helicity "
            f"(expected helicity={expected}, "
            f"got {int(np.asarray(solution.helicity))})."
        )
    selected_radius = problem.radius if radius is None else radius
    boundary = vmec_boundary(
        solution,
        selected_radius,
        ntheta=problem.ntheta,
        mpol=problem.mpol,
        ntor=problem.ntor,
        newton_iterations=problem.newton_iterations,
        toroidal_angle_tolerance=problem.toroidal_angle_tolerance,
    )
    _require_converged_boundary(boundary)
    valid = boundary.toroidal_angle_converged & helicity_matches
    if not bool(problem.input.lasym):
        symmetric_boundary = ~_boundary_is_asymmetric(boundary, solution, _VMEX_ASYMMETRY_TOLERANCE)
        if _concrete_bool(symmetric_boundary) is False:
            raise ValueError(
                "Cannot map a non-stellarator-symmetric boundary (nonzero RBS/ZBC) "
                "into a VMEX problem with lasym=False."
            )
        valid = valid & symmetric_boundary
    # A traced failure (unconverged inversion, helicity jump, or asymmetry on lasym=False)
    # poisons the boundary with NaN instead of raising inside tracing.
    return _parameters_from_boundary(problem, solution, boundary, selected_radius, valid=valid)


def to_vmex_problem(
    solution: NearAxisSolution,
    *,
    r: float = 0.03,
    qs_surfaces: Any = None,
    helicity_m: int = 1,
    helicity_n: int | None = None,
    ntheta: int = 24,
    mpol: int = 6,
    ntor: int = 6,
    newton_iterations: int = 6,
    toroidal_angle_tolerance: float = 0.0,
    ns_array: Any = (15, 31),
    ftol_array: Any | None = None,
    ftol: float = 1.0e-10,
    max_iterations: int = 5000,
    adjoint_tol: float = 1.0e-11,
    multigrid: bool = True,
    device: Any = None,
) -> VmexProblem:
    """Create a differentiable fixed-boundary VMEX problem without disk I/O.

    ``mpol`` is the maximum retained poloidal Fourier index in the
    NEARAX conversion. VMEX therefore receives ``MPOL = mpol + 1``.
    Pressure and current use the same near-axis-consistent profiles as
    :func:`nearax.to_vmec`. ``qs_surfaces`` defaults to ``(0.25, 0.5, 0.75, 1.0)``,
    or to none for a quasi-isodynamic solution. The default ``ftol`` suits optimization;
    comparisons with the near-axis transform at small ``r`` need a much smaller one.
    """

    vmex = _import_vmex()
    if qs_surfaces is None:
        qs_surfaces = (0.25, 0.5, 0.75, 1.0) if solution.qi is None else ()
    radius = float(r)
    _require(np.isfinite(radius) and radius > 0, "r must be positive and finite.")
    surfaces = _validated_surfaces(qs_surfaces)
    ns, tolerances, iteration_limits = _validated_radial_controls(
        ns_array, ftol_array, ftol=ftol, max_iterations=max_iterations
    )
    handedness = solution.inputs.sG * solution.inputs.spsi
    reference_helicity = int(np.asarray(solution.helicity))
    helicity_used = bool(surfaces) and helicity_n is None
    if helicity_n is None:
        # |B| depends on theta + helicity nfp phi here, and theta changes sign as iota does.
        helicity_n = handedness * reference_helicity
    _require(_is_integer(helicity_m), "helicity_m must be an integer.")
    _require(_is_integer(helicity_n), "helicity_n must be an integer.")
    _require(
        np.isfinite(adjoint_tol) and adjoint_tol > 0, "adjoint_tol must be positive and finite."
    )
    _require(
        np.isfinite(toroidal_angle_tolerance) and toroidal_angle_tolerance >= 0,
        "toroidal_angle_tolerance must be nonnegative and finite.",
    )
    _validated_resolution(
        solution, ntheta=ntheta, mpol=mpol, ntor=ntor, newton_iterations=newton_iterations
    )

    boundary = vmec_boundary(
        solution,
        radius,
        ntheta=ntheta,
        mpol=mpol,
        ntor=ntor,
        newton_iterations=newton_iterations,
        toroidal_angle_tolerance=toroidal_angle_tolerance,
    )
    _require_converged_boundary(boundary)
    lasym = _is_asymmetric(boundary, solution, _VMEX_ASYMMETRY_TOLERANCE)
    if lasym and surfaces:
        raise NotImplementedError(
            "VMEX's traceable quasisymmetry profile currently supports "
            "stellarator-symmetric equilibria only; pass qs_surfaces=() to "
            "solve an asymmetric equilibrium without that diagnostic."
        )

    inputs = solution.inputs
    axis = inputs.axis
    if not lasym:
        _warn_if_dropped_asymmetry(boundary, nfp=axis.nfp, radius=radius)
        zeros = jnp.zeros_like(boundary.RBC)
        grid = dict(
            ntheta=boundary.ntheta,
            nphi=boundary.R.shape[1],
            nfp=axis.nfp,
            mpol=boundary.mpol,
            ntor=boundary.ntor,
        )
        fit_R = _reconstruct_surface(boundary.RBC, zeros, **grid)
        fit_Z = _reconstruct_surface(zeros, boundary.ZBS, **grid)
        boundary = dataclasses.replace(
            boundary,
            RBS=zeros,
            ZBC=zeros,
            maximum_R_reconstruction_error=jnp.max(jnp.abs(boundary.R - fit_R)),
            maximum_Z_reconstruction_error=jnp.max(jnp.abs(boundary.Z - fit_Z)),
        )
    rbc, rbs, zbc, zbs = (
        np.asarray(jax.device_get(value))
        for value in (boundary.RBC, boundary.RBS, boundary.ZBC, boundary.ZBS)
    )
    pressure_axis, phiedge, curtor = map(float, _near_axis_profiles(inputs, radius))
    am = np.zeros(21)
    am[:2] = (pressure_axis, -pressure_axis)
    ac = np.zeros(21)
    ac[0] = 1.0
    vmex_input = vmex.VmecInput(
        lasym=lasym,
        lfreeb=False,
        nfp=axis.nfp,
        mpol=boundary.RBC.shape[1],
        ntor=boundary.ntor,
        ns_array=np.asarray(ns),
        ftol_array=np.asarray(tolerances),
        niter_array=np.asarray(iteration_limits),
        delt=0.9,
        tcon0=2.0,
        phiedge=phiedge,
        pres_scale=1.0,
        am=am,
        ncurr=1,
        ac=ac,
        curtor=curtor,
        raxis_c=np.asarray(axis.rc),
        raxis_s=-np.asarray(axis.rs),
        zaxis_c=np.asarray(axis.zc),
        zaxis_s=-np.asarray(axis.zs),
        rbc=rbc,
        rbs=rbs,
        zbc=zbc,
        zbs=zbs,
    )
    parameters = vmex.implicit.params_from_input(vmex_input, device=device)
    problem = VmexProblem(
        input=vmex_input,
        parameters=parameters,
        boundary=boundary,
        radius=radius,
        qs_surfaces=surfaces,
        helicity_m=helicity_m,
        helicity_n=helicity_n,
        handedness=handedness,
        reference_helicity=reference_helicity if helicity_used else None,
        ntheta=ntheta,
        mpol=mpol,
        ntor=ntor,
        newton_iterations=newton_iterations,
        toroidal_angle_tolerance=float(toroidal_angle_tolerance),
        ftol=float(ftol),
        max_iterations=max_iterations,
        adjoint_tol=float(adjoint_tol),
        multigrid=bool(multigrid),
        device=device,
        vmex_version=str(vmex.__version__),
    )
    return dataclasses.replace(
        problem,
        parameters=_parameters_from_boundary(
            problem, solution, boundary, radius, valid=boundary.toroidal_angle_converged
        ),
    )


def _radial_quantities(problem: VmexProblem, vmex_solution: Any) -> VmexRadialQuantities:
    vmex = _import_vmex()
    runtime = vmex_solution.runtime
    if runtime is None:
        raise RuntimeError("VMEX did not retain the runtime required for radial diagnostics.")
    iota_vmec = vmex.implicit.iota_profile(vmex_solution.state, runtime)
    s = jnp.linspace(0.0, 1.0, iota_vmec.shape[0], dtype=iota_vmec.dtype)
    surfaces = jnp.asarray(problem.qs_surfaces, dtype=iota_vmec.dtype)
    if problem.qs_surfaces:
        qs = vmex.optimize.QuasisymmetryRatioResidual(
            problem.qs_surfaces, problem.helicity_m, problem.helicity_n
        )
        quasisymmetry = qs.profile_state(vmex_solution.state, runtime)
    else:
        quasisymmetry = jnp.zeros((0,), dtype=iota_vmec.dtype)
    return VmexRadialQuantities(
        s=s,
        iota=-problem.handedness * iota_vmec,
        iota_vmec=iota_vmec,
        qs_surfaces=surfaces,
        quasisymmetry=quasisymmetry,
        magnetic_well=vmex.optimize.magnetic_well(vmex_solution.state, runtime),
        aspect=vmex.optimize.aspect_ratio(vmex_solution.state, runtime),
        volume=vmex.optimize.volume(vmex_solution.state, runtime),
        magnetic_energy=vmex_solution.wb,
        thermal_energy=vmex_solution.wp,
    )


def solve_vmex(problem: VmexProblem, parameters: Any | None = None) -> VmexEquilibrium:
    """Solve one VMEX problem with implicit-AD-compatible parameters."""

    vmex = _import_vmex()
    selected_parameters = problem.parameters if parameters is None else parameters
    solution = vmex.implicit.run(
        problem.input,
        selected_parameters,
        ftol=problem.ftol,
        max_iterations=problem.max_iterations,
        adjoint_tol=problem.adjoint_tol,
        multigrid=problem.multigrid,
        device=problem.device,
    )
    return VmexEquilibrium(solution=solution, quantities=_radial_quantities(problem, solution))


def vmex_radial_quantities(
    problem: VmexProblem, parameters: Any | None = None
) -> VmexRadialQuantities:
    """Solve and return only the differentiable VMEX diagnostic pytree."""

    return solve_vmex(problem, parameters).quantities
