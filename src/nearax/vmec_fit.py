"""Near-axis solution of a VMEC equilibrium, from its inner surfaces in Boozer angles.

VMEX reads the file and booz_xform_jax does the transform. Both are imported lazily.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from solvax import LeastSquaresConfig, implicit_least_squares

from nearax.first_order import solve
from nearax.geometry import Axis, compute_axis_geometry
from nearax.models import NearAxisSolution
from nearax.second_order import MU0
from nearax.vmec import _concrete_bool


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class VmecFit:
    """Near-axis ``solution`` of an equilibrium and the equilibrium profiles behind it.

    ``B0`` to ``B2s`` are the coefficients in the field strength of the equilibrium,
    ``B0 + r (B1c cos(vartheta) + B1s sin(vartheta)) + r**2 (B20 + B2c cos(2 vartheta)
    + B2s sin(2 vartheta))``, on ``solution.varphi``. Quasisymmetry makes each one constant.
    ``sigma`` and ``elongation`` come from the shape of the surfaces, ``iota`` and
    ``d2_volume_d_psi2`` from their profiles. The solution computes these four on its own.
    ``r`` holds the radii used [m] and ``spectrum`` the Boozer harmonics there.
    """

    solution: NearAxisSolution
    B0: jax.Array
    B1c: jax.Array
    B1s: jax.Array
    B20: jax.Array
    B2c: jax.Array
    B2s: jax.Array
    sigma: jax.Array
    elongation: jax.Array
    iota: jax.Array
    d2_volume_d_psi2: jax.Array
    r: jax.Array
    spectrum: dict[str, Any]

    def mean(self, name: str) -> jax.Array:
        """Average of a profile over the Boozer angle."""

        return _average(getattr(self, name), self.solution.geometry)

    def deviation(self, name: str) -> jax.Array:
        """Rms difference between a profile and its mean."""

        square = (getattr(self, name) - self.mean(name)) ** 2
        return jnp.sqrt(_average(square, self.solution.geometry))

    def surface_field_strength(
        self, surface: int = -1, *, ntheta: int = 64
    ) -> tuple[jax.Array, jax.Array]:
        """``|B|`` [T] of the equilibrium and of the solution at radius ``r[surface]``.

        Both have shape ``(ntheta, nphi)``, on uniform ``vartheta`` and on ``solution.varphi``.
        """

        q, r = self.solution, self.r[surface]
        vartheta = 2 * jnp.pi / ntheta * jnp.arange(ntheta)[:, None]
        xm, xn = np.asarray(self.spectrum["xm_b"]), np.asarray(self.spectrum["xn_b"])
        coefficients = _complex(self.spectrum, "bmnc_b", "bmns_b")[surface]
        turns = xm * q.helicity * q.inputs.axis.nfp - xn
        profiles = coefficients * jnp.exp(1j * q.varphi[:, None] * turns)
        equilibrium = jnp.real(
            jnp.exp(-1j * (vartheta + self.spectrum["origin"]) * xm) @ profiles.T
        )
        near_axis = q.B0 * (1 + r * q.etabar * jnp.cos(vartheta)) + jnp.zeros_like(q.varphi)
        if q.second_order is not None:
            second = q.B20 + q.B2c * jnp.cos(2 * vartheta) + q.B2s * jnp.sin(2 * vartheta)
            near_axis = near_axis + r**2 * second
        return equilibrium, near_axis


def _average(values: jax.Array, geometry: Any) -> jax.Array:
    weights = geometry.d_varphi_d_phi
    return jnp.sum(values * weights) / jnp.sum(weights)


def _complex(spectrum: dict[str, Any], cosine: str, sine: str) -> jax.Array:
    """``F`` in ``Re(F exp(i (m theta_B - n phi)))``, one row per surface."""

    parts = [spectrum[name] for name in (cosine, sine)]
    real, imaginary = (0.0 if part is None else jnp.asarray(part) for part in parts)
    return real - 1j * imaginary


def _spectrum_from_wout(wout: Any, s_max: float, mboz: int, nboz: int) -> dict[str, Any]:
    from booz_xform_jax import Booz_xform

    if isinstance(wout, (str, Path)):
        from vmex import read_wout

        wout = read_wout(wout)
    transform = Booz_xform()
    transform.read_wout_data(wout, flux=True)
    transform.mboz, transform.nboz = mboz, nboz
    rows = np.flatnonzero(transform.s_in < s_max)
    transform.compute_surfs = rows.tolist()
    result = transform.run_jax()
    zero = np.zeros_like(wout.raxis_cc)
    rs, zc = (value if wout.lasym else zero for value in (wout.raxis_cs, wout.zaxis_cc))
    names = [f"{name}{kind}_b" for name in ("bmn", "rmn", "zmn", "pmn") for kind in "cs"]
    return {name: result.get(name) for name in (*names, "gmnc_b", "iota_b")} | dict(
        xm_b=result["ixm_b"],
        xn_b=result["ixn_b"],
        I_b=result["buco_b"],
        s_b=transform.s_in[rows],
        psi_edge=wout.phi[-1] / (2 * np.pi),
        pressure_b=wout.pres[rows + 1],
        axis=Axis(rc=wout.raxis_cc, rs=-rs, zc=zc, zs=-wout.zaxis_cs, nfp=int(wout.nfp)),
        symmetric=not wout.lasym,
    )


def _spectrum_from_state(equilibrium: Any, s_max: float, mboz: int, nboz: int) -> dict[str, Any]:
    """The same quantities from a solved VMEX state, traceable by JAX."""

    from vmex import wout_tables_from_state
    from vmex.core.omnigenity import boozer_spectrum_state

    state, runtime = equilibrium.state, equilibrium.runtime
    if runtime is None or runtime.setup.lasym or runtime.gamma != 0:
        raise ValueError("A VMEX state needs its runtime, lasym = False and gamma = 0.")
    cells = state.R_cos.shape[0] - 1
    rows = np.flatnonzero(np.arange(cells) + 0.5 < s_max * cells)
    s = (rows + 0.5) / cells
    spectrum = boozer_spectrum_state(
        state, runtime, surfaces=s, mboz=mboz, nboz=nboz, geometry=True
    )
    tables = wout_tables_from_state(state, runtime)
    axis_modes = tables["xm"] == 0
    rc, zs = (tables[name][0, axis_modes] for name in ("rmnc", "zmns"))
    return spectrum | dict(
        pressure_b=runtime.setup.mass[rows + 1] / MU0,
        axis=Axis.stellarator_symmetric(rc=rc, zs=-zs, nfp=spectrum["nfp"]),
        symmetric=True,
    )


def _radial_fit(s: jax.Array, values: jax.Array, m: int, degree: int) -> jax.Array:
    """``c`` in ``values = s**(m/2) (c[0] + c[1] s + ...)`` by least squares with weight ``s``."""

    q, r = jnp.linalg.qr(s[:, None] ** (1 + m / 2 + jnp.arange(degree + 1)))
    return jax.scipy.linalg.solve_triangular(r, q.T @ (s[:, None] * values))


def _fit(
    spectrum: dict[str, Any], *, skip: int, degree: int, nphi: int, order: int | str
) -> VmecFit:
    axis, symmetric = spectrum["axis"], spectrum["symmetric"]
    xm, xn = np.asarray(spectrum["xm_b"]), np.asarray(spectrum["xn_b"])
    radial = [name for name, value in spectrum.items() if name.endswith("_b") and name[0] != "x"]
    spectrum = spectrum | {n: spectrum[n][skip:] for n in radial if spectrum[n] is not None}
    s = jnp.asarray(spectrum["s_b"])
    if s.size <= degree:
        raise ValueError(f"The fit has {s.size} surfaces: raise s_max or lower skip or degree.")
    geometry = compute_axis_geometry(axis, nphi=nphi)
    turns = geometry.frame_helicity * axis.nfp

    first = _complex(spectrum, "bmnc_b", "bmns_b")[-1, xm == 1]
    quasisymmetric = xn[xm == 1][jnp.argmax(jnp.abs(first))] == turns
    if _concrete_bool(quasisymmetric) is False:
        raise ValueError(
            f"The largest m = 1 harmonic of |B| is not n = {int(turns)}, the rotation of the axis "
            "normal, so the field is not close to quasisymmetry near its axis."
        )

    def harmonic(name, m):
        """Radial coefficients of ``F`` in ``Re(F exp(-i m vartheta))``, on the axis grid."""

        table = _complex(spectrum, f"{name}mnc_b", f"{name}mns_b")[:, xm == m]
        # theta_B = -theta is left-handed, and vartheta = theta + turns phi.
        phase = jnp.exp(1j * geometry.varphi[:, None] * (m * turns - xn[xm == m]))
        return _radial_fit(s, table, m, degree) @ phase.T

    def profile(values):
        return _radial_fit(s, jnp.asarray(values)[:, None], 0, degree)[:, 0]

    even = jnp.real(harmonic("b", 0))
    B0 = _average(even[0], geometry)
    scale = jnp.sqrt(2 * jnp.abs(spectrum["psi_edge"]) / B0)  # r = scale sqrt(s)
    B1, B2 = harmonic("b", 1)[0] / scale, harmonic("b", 2)[0] / scale**2
    # The origin of theta is free. Outboard theta = 0 gives etabar < 0, and asymmetric files can
    # have any origin. Turning vartheta by this angle gives etabar > 0 and a mean B1s of zero.
    origin = jnp.angle(_average(B1, geometry))
    turn = jnp.exp(-1j * origin)
    B1, B2 = turn * B1, turn**2 * B2

    shift = [harmonic(name, 1)[0] * turn / scale for name in "rpz"]
    shift = jnp.stack((shift[0], shift[1] * geometry.samples.R, shift[2]), axis=-1)
    X1 = jnp.sum(shift * geometry.normal_cylindrical, axis=-1)
    Y1 = jnp.sum(shift * geometry.binormal_cylindrical, axis=-1)
    p, q = jnp.abs(X1) ** 2 + jnp.abs(Y1) ** 2, jnp.imag(jnp.conj(X1) * Y1)
    sigma = jnp.real(Y1) / jnp.imag(Y1)

    volume = profile(jnp.abs(spectrum["gmnc_b"][:, (xm == 0) & (xn == 0)][:, 0]))
    solution = solve(
        axis=axis,
        etabar=_average(jnp.real(B1), geometry) / B0,
        B0=B0,
        sigma0=0.0 if symmetric else sigma[0],
        # The current is left-handed like theta_B, and I / psi keeps its sign when B reverses.
        I2=-jnp.sign(spectrum["psi_edge"]) * profile(spectrum["I_b"])[1] / scale**2,
        p2=profile(spectrum["pressure_b"])[1] / scale**2,
        B2c=_average(jnp.real(B2), geometry),
        B2s=0.0 if symmetric else _average(jnp.imag(B2), geometry),
        nphi=nphi,
        order=order,
    )
    return VmecFit(
        solution=solution,
        B0=even[0],
        B1c=jnp.real(B1),
        B1s=jnp.imag(B1),
        B20=even[1] / scale**2,
        B2c=jnp.real(B2),
        B2s=jnp.imag(B2),
        sigma=sigma,
        elongation=(p + jnp.sqrt(jnp.maximum(p**2 - 4 * q**2, 0))) / (2 * jnp.abs(q)),
        iota=-profile(spectrum["iota_b"])[0],
        d2_volume_d_psi2=4 * jnp.pi**2 * volume[1] / jnp.abs(spectrum["psi_edge"]),
        r=scale * jnp.sqrt(s),
        spectrum=spectrum | dict(origin=origin),
    )


def _polish(fit: VmecFit) -> VmecFit:
    """Move the axis, ``etabar`` and ``B2c`` to the least-squares solution at ``r[-1]``.

    The residuals are the axis displacement over ``r``, the relative field error of each
    harmonic at ``r``, and the error in ``iota``.
    """

    start, r = fit.solution, fit.r[-1]
    inputs, geometry = start.inputs, start.geometry
    axis, B0 = inputs.axis, inputs.B0
    modes = min(axis.nfourier, 8)
    names = ("rc", "zs") if fit.spectrum["symmetric"] else ("rc", "rs", "zc", "zs")
    decay = r * jnp.exp(-jnp.arange(1.0, modes))
    weights = jnp.sqrt(geometry.d_varphi_d_phi / jnp.sum(geometry.d_varphi_d_phi))

    def solution(x):
        *shifts, scalars = jnp.split(x, [k * (modes - 1) for k in range(1, len(names) + 1)])
        moved = {
            name: getattr(axis, name).at[1:modes].add(decay * shift)
            for name, shift in zip(names, shifts, strict=True)
        }
        new = replace(
            inputs,
            axis=replace(axis, **moved),
            etabar=inputs.etabar + scalars[0] / r,
            B2c=inputs.B2c + scalars[1] * B0 / r**2,
        )
        return solve(**{field.name: getattr(new, field.name) for field in fields(new)})

    def residual(x):
        new = solution(x)
        local = (
            (new.R0 - start.R0) / r,
            (new.Z0 - start.Z0) / r,
            (fit.B1c / B0 - new.etabar) * r,
            (fit.B20 - new.B20) / B0 * r**2,
            (fit.B2c - new.B2c) / B0 * r**2,
        )
        return jnp.append((jnp.stack(local) * weights).ravel(), new.iota - fit.iota)

    x0 = jnp.zeros(len(names) * (modes - 1) + 2)
    config = LeastSquaresConfig(rtol=1e-10, max_steps=60)
    return replace(fit, solution=solution(implicit_least_squares(residual, x0, config=config)))


def _warn_if_poor(fit: VmecFit, polished: bool) -> None:
    # Of 15 published equilibria, the good fits are below 2 % in all three errors and the poor
    # ones above 5 % in at least one.
    limit = 0.05
    # The floor is for axisymmetric vacuum fields, where iota is zero.
    error = jnp.abs(fit.solution.iota - fit.iota) / jnp.maximum(jnp.abs(fit.iota), 0.01)
    B1c, B1s = (fit.deviation(name) / fit.mean("B1c") for name in ("B1c", "B1s"))
    good = jnp.maximum(error, jnp.maximum(B1c, B1s)) <= limit  # False for NaN
    if _concrete_bool(good) is not False:
        return
    advice = "polish=True matches iota. " if error > limit and not polished else ""
    warnings.warn(
        f"Poor near-axis fit: iota is {float(fit.solution.iota):.4g} near the axis and "
        f"{float(fit.iota):.4g} in VMEC, and the rms deviations of B1c and B1s from "
        f"quasisymmetry are {float(B1c):.1%} and {float(B1s):.1%} of the mean B1c "
        f"(limit {limit:.0%} each). {advice}A finer radial mesh in VMEC lowers its error near the "
        "axis. A field that is not quasisymmetric there has no accurate fit.",
        stacklevel=3,
    )


def from_vmec(
    equilibrium: Any,
    *,
    s_max: float = 0.5,
    skip: int = 5,
    degree: int = 3,
    polish: bool = False,
    nphi: int = 61,
    order: int | str = 2,
    mboz: int = 16,
    nboz: int = 20,
) -> VmecFit:
    """Near-axis solution of a quasisymmetric VMEC equilibrium.

    ``equilibrium`` is the path of a ``wout`` file, a ``vmex.WoutData``, or a solved VMEX state
    with its runtime (:class:`nearax.VmexEquilibrium` or ``vmex.implicit.run``). JAX
    differentiates through the state. Needs ``vmex`` and ``booz_xform_jax``.

    Each Boozer harmonic is fitted by ``s**(m/2)`` times a polynomial of ``degree`` in the
    normalized flux, on the surfaces with ``s < s_max`` except the first ``skip``, where VMEC is
    least accurate. This gives the axis, ``B0``, ``etabar``, ``sigma0``, ``I2``, ``p2``, ``B2c``
    and ``B2s``. With ``polish``, the axis, ``etabar`` and ``B2c`` then move to reduce the errors
    in ``iota``, ``B20``, ``B2c`` and ``etabar``. Use it if ``fit.iota`` and ``fit.solution.iota``
    differ. A fit with an error above 5 % in ``iota``, ``B1c`` or ``B1s`` gives a warning. The
    solution has ``sG = spsi = 1``: reversing the field changes no near-axis geometry.
    """

    in_memory = getattr(equilibrium, "solution", equilibrium)
    load = _spectrum_from_state if hasattr(in_memory, "state") else _spectrum_from_wout
    spectrum = load(in_memory, s_max, mboz, nboz)
    fit = _fit(spectrum, skip=skip, degree=degree, nphi=nphi, order=order)
    fit = _polish(fit) if polish else fit
    _warn_if_poor(fit, polish)
    return fit
