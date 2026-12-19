"""First-order quasisymmetric near-axis construction."""

from dataclasses import replace
from functools import cache, partial
from typing import Any

import jax
import jax.numpy as jnp

from pyqsc_jax.geometry import Axis, AxisGeometry, compute_axis_geometry
from pyqsc_jax.models import NearAxisInputs, NearAxisSolution, RootSolveReport
from pyqsc_jax.solvers import DEFAULT_ROOT_OPTIONS, RootSolveOptions, implicit_dense_root
from pyqsc_jax.spectral import _untwist

ArrayLike = Any


def sigma_from_state(state: ArrayLike, sigma0: ArrayLike) -> jax.Array:
    """Replace the state-vector iota slot by the prescribed ``sigma(0)``."""

    return jnp.asarray(state).at[0].set(jnp.asarray(sigma0))


def sigma_residual(
    state: ArrayLike, *, inputs: NearAxisInputs, geometry: AxisGeometry
) -> jax.Array:
    """Periodic first-order sigma-equation residual."""

    state = jnp.asarray(state)
    sigma = sigma_from_state(state, inputs.sigma0)
    iota = state[0]
    return sigma_equation(sigma, iota, inputs=inputs, geometry=geometry)


def sigma_equation(
    sigma: ArrayLike, iota: ArrayLike, *, inputs: NearAxisInputs, geometry: AxisGeometry
) -> jax.Array:
    """Periodic sigma equation for explicit sigma, iota, and inputs."""

    sigma = jnp.asarray(sigma)
    iota = jnp.asarray(iota)
    helicity = geometry.frame_helicity * inputs.spsi * inputs.sG
    iotaN = iota + helicity * inputs.axis.nfp
    eta_over_curvature_squared = inputs.etabar**2 / geometry.curvature**2
    G0_over_B0 = inputs.sG * geometry.abs_G0_over_B0
    return (
        geometry.d_d_varphi @ sigma
        + iotaN * (eta_over_curvature_squared**2 + 1 + sigma**2)
        - 2
        * eta_over_curvature_squared
        * (-inputs.spsi * geometry.torsion + inputs.I2 / inputs.B0)
        * G0_over_B0
    )


def solve_sigma(
    inputs: NearAxisInputs,
    geometry: AxisGeometry,
    *,
    root_options: RootSolveOptions = DEFAULT_ROOT_OPTIONS,
) -> tuple[jax.Array, jax.Array, RootSolveReport]:
    """Solve for periodic sigma and rotational transform."""

    initial_state = jnp.full((inputs.nphi,), inputs.sigma0)
    initial_state = initial_state.at[0].set(0.0)
    residual_function = lambda state: sigma_residual(  # noqa: E731
        state, inputs=inputs, geometry=geometry
    )
    state, report = implicit_dense_root(residual_function, initial_state, options=root_options)
    return sigma_from_state(state, inputs.sigma0), state[0], report


def _assemble_gradient(
    tangent: jax.Array,
    normal: jax.Array,
    binormal: jax.Array,
    *,
    nn: jax.Array,
    bn: jax.Array,
    nb: jax.Array,
    bb: jax.Array,
    tn: jax.Array,
    nt: jax.Array,
    tt: jax.Array,
) -> jax.Array:
    outer = lambda left, right: jnp.einsum("ni,nj->nij", left, right)  # noqa: E731
    pyqsc_component_expression = (
        nn[:, None, None] * outer(normal, normal)
        + bn[:, None, None] * outer(binormal, normal)
        + nb[:, None, None] * outer(normal, binormal)
        + bb[:, None, None] * outer(binormal, binormal)
        + tn[:, None, None] * outer(tangent, normal)
        + nt[:, None, None] * outer(normal, tangent)
        + tt[:, None, None] * outer(tangent, tangent)
    )
    return jnp.swapaxes(pyqsc_component_expression, -1, -2)


def first_order_solution(
    inputs: NearAxisInputs,
    geometry: AxisGeometry,
    sigma: jax.Array,
    iota: jax.Array,
    root_report: RootSolveReport,
) -> NearAxisSolution:
    """Assemble first-order shape coefficients, fields, and diagnostics."""

    helicity = geometry.frame_helicity * inputs.spsi * inputs.sG
    iotaN = iota + helicity * inputs.axis.nfp
    G0 = inputs.sG * geometry.abs_G0_over_B0 * inputs.B0
    X1s = jnp.zeros_like(geometry.curvature)
    X1c = inputs.etabar / geometry.curvature
    Y1s = inputs.sG * inputs.spsi * geometry.curvature / inputs.etabar
    Y1c = inputs.sG * inputs.spsi * geometry.curvature * sigma / inputs.etabar

    untwisting_angle = -helicity * inputs.axis.nfp * geometry.varphi
    X1s_untwisted, X1c_untwisted = _untwist(X1s, X1c, untwisting_angle)
    Y1s_untwisted, Y1c_untwisted = _untwist(Y1s, Y1c, untwisting_angle)

    p = X1s**2 + X1c**2 + Y1s**2 + Y1c**2
    q = X1s * Y1c - X1c * Y1s
    elongation = (p + jnp.sqrt(p**2 - 4 * q**2)) / (2 * jnp.abs(q))
    mean_elongation = jnp.sum(elongation * geometry.d_l_d_phi) / jnp.sum(geometry.d_l_d_phi)

    d_X1c_d_varphi = geometry.d_d_varphi @ X1c
    d_Y1s_d_varphi = geometry.d_d_varphi @ Y1s
    d_Y1c_d_varphi = geometry.d_d_varphi @ Y1c
    factor = inputs.spsi * inputs.B0 / geometry.abs_G0_over_B0
    tn = inputs.sG * inputs.B0 * geometry.curvature
    nt = tn
    bb = factor * (X1c * d_Y1s_d_varphi - iotaN * X1c * Y1c)
    nn = factor * (d_X1c_d_varphi * Y1s + iotaN * X1c * Y1c)
    bn = factor * (
        -inputs.sG * inputs.spsi * geometry.abs_G0_over_B0 * geometry.torsion - iotaN * X1c**2
    )
    nb = factor * (
        d_Y1c_d_varphi * Y1s
        - d_Y1s_d_varphi * Y1c
        + inputs.sG * inputs.spsi * geometry.abs_G0_over_B0 * geometry.torsion
        + iotaN * (Y1s**2 + Y1c**2)
    )
    tt = jnp.zeros_like(tn)
    grad_B_axis_cylindrical = _assemble_gradient(
        geometry.tangent_cylindrical,
        geometry.normal_cylindrical,
        geometry.binormal_cylindrical,
        nn=nn,
        bn=bn,
        nb=nb,
        bb=bb,
        tn=tn,
        nt=nt,
        tt=tt,
    )
    grad_B_axis = _assemble_gradient(
        geometry.tangent_cartesian,
        geometry.normal_cartesian,
        geometry.binormal_cartesian,
        nn=nn,
        bn=bn,
        nb=nb,
        bb=bb,
        tn=tn,
        nt=nt,
        tt=tt,
    )
    grad_B_frobenius_squared = jnp.sum(grad_B_axis**2, axis=(-2, -1))
    L_grad_B = inputs.B0 * jnp.sqrt(2 / grad_B_frobenius_squared)
    B_axis_cylindrical = inputs.sG * inputs.B0 * geometry.tangent_cylindrical
    B_axis = inputs.sG * inputs.B0 * geometry.tangent_cartesian

    return NearAxisSolution(
        inputs=inputs,
        geometry=geometry,
        root_report=root_report,
        sigma=sigma,
        iota=iota,
        iotaN=iotaN,
        helicity=helicity,
        G0=G0,
        X1s=X1s,
        X1c=X1c,
        Y1s=Y1s,
        Y1c=Y1c,
        X1s_untwisted=X1s_untwisted,
        X1c_untwisted=X1c_untwisted,
        Y1s_untwisted=Y1s_untwisted,
        Y1c_untwisted=Y1c_untwisted,
        elongation=elongation,
        mean_elongation=mean_elongation,
        B_axis_cylindrical=B_axis_cylindrical,
        B_axis=B_axis,
        grad_B_axis_cylindrical=grad_B_axis_cylindrical,
        grad_B_axis=grad_B_axis,
        L_grad_B=L_grad_B,
    )


def _normalize_order(order: int | str) -> int:
    if order in (1, "r1"):
        return 1
    if order in (2, "r2"):
        return 2
    if order in (3, "r3"):
        return 3
    raise ValueError("order must be 1, 2, 3, 'r1', 'r2', or 'r3'.")


def solve(
    *,
    axis: Axis,
    etabar: ArrayLike,
    B0: ArrayLike = 1.0,
    sigma0: ArrayLike = 0.0,
    I2: ArrayLike = 0.0,
    p2: ArrayLike = 0.0,
    B2c: ArrayLike = 0.0,
    B2s: ArrayLike = 0.0,
    nphi: int = 61,
    order: int | str = 1,
    sG: int = 1,
    spsi: int = 1,
    root_options: RootSolveOptions = DEFAULT_ROOT_OPTIONS,
    diagnostics: bool = False,
) -> NearAxisSolution:
    """Construct the near-axis solution for a prescribed axis and ``etabar``.

    Solves the first-order sigma equation for ``sigma(varphi)`` and ``iota``;
    for ``order >= 2`` (``"r2"``) the second-order equations, and for
    ``order == 3`` (``"r3"``) the pyQSC-compatible third-order flux correction.
    Lengths in meters, fields in tesla, ``p2`` in Pa/m^2, ``I2`` in T/m.
    ``nphi`` is the number of grid points per field period.

    The computation is jitted with ``nphi``, ``order``, ``sG``, ``spsi``,
    ``root_options``, ``diagnostics``, the field-period count and the number of
    axis modes static; scalar inputs are converted to float arrays first, so
    new values never retrace. ``diagnostics=True`` also stores the Mercier,
    field-jet and singular-radius diagnostics and exact condition numbers in the
    solution; otherwise those attributes are computed on access. Requires
    64-bit floats (``jax_enable_x64``).
    """

    scalars = {
        name: jnp.asarray(value, dtype=float)
        for name, value in dict(
            etabar=etabar, B0=B0, sigma0=sigma0, I2=I2, p2=p2, B2c=B2c, B2s=B2s
        ).items()
    }
    if not isinstance(axis, Axis):
        raise TypeError("axis must be an Axis.")
    return _solve(
        axis,
        **scalars,
        nphi=nphi,
        order=_normalize_order(order),
        sG=sG,
        spsi=spsi,
        root_options=root_options,
        diagnostics=bool(diagnostics),
    )


@partial(jax.jit, static_argnames=("nphi", "order", "sG", "spsi", "root_options", "diagnostics"))
def _solve(
    axis: Axis,
    *,
    etabar: jax.Array,
    B0: jax.Array,
    sigma0: jax.Array,
    I2: jax.Array,
    p2: jax.Array,
    B2c: jax.Array,
    B2s: jax.Array,
    nphi: int,
    order: int,
    sG: int,
    spsi: int,
    root_options: RootSolveOptions,
    diagnostics: bool,
) -> NearAxisSolution:
    inputs = NearAxisInputs(
        axis=axis,
        etabar=etabar,
        B0=B0,
        sigma0=sigma0,
        I2=I2,
        p2=p2,
        B2c=B2c,
        B2s=B2s,
        nphi=nphi,
        order=order,
        sG=sG,
        spsi=spsi,
    )
    if diagnostics:
        root_options = replace(root_options, exact_condition_number=True)
    geometry = compute_axis_geometry(axis, nphi=nphi)
    sigma, solved_iota, root_report = solve_sigma(inputs, geometry, root_options=root_options)
    solution = first_order_solution(inputs, geometry, sigma, solved_iota, root_report)
    if order >= 2:
        from pyqsc_jax.second_order import solve_second_order

        solution = solve_second_order(solution, attach_diagnostics=diagnostics)
    if order == 3:
        from pyqsc_jax.third_order import solve_third_order

        solution = solve_third_order(solution)
    return solution


def Qsc(
    rc: ArrayLike,
    zs: ArrayLike,
    rs: ArrayLike = (),
    zc: ArrayLike = (),
    nfp: int = 1,
    etabar: ArrayLike = 1.0,
    sigma0: ArrayLike = 0.0,
    B0: ArrayLike = 1.0,
    I2: ArrayLike = 0.0,
    sG: int = 1,
    spsi: int = 1,
    nphi: int = 61,
    B2s: ArrayLike = 0.0,
    B2c: ArrayLike = 0.0,
    p2: ArrayLike = 0.0,
    order: int | str = "r1",
    *,
    diagnostics: bool = False,
    root_options: RootSolveOptions = DEFAULT_ROOT_OPTIONS,
) -> NearAxisSolution:
    """Solve in classic pyQSC argument order and return an immutable solution.

    ``Qsc.from_paper(name, **overrides)`` uses bundled pyQSC inputs.
    Keep the name static when tracing.
    """
    return solve(
        axis=Axis(rc=rc, rs=rs, zc=zc, zs=zs, nfp=nfp),
        etabar=etabar,
        sigma0=sigma0,
        B0=B0,
        I2=I2,
        sG=sG,
        spsi=spsi,
        nphi=nphi,
        B2s=B2s,
        B2c=B2c,
        p2=p2,
        order=order,
        diagnostics=diagnostics,
        root_options=root_options,
    )


@cache
def _paper_inputs() -> dict[str, dict[str, Any]]:
    import tomllib
    from importlib.resources import files

    return tomllib.loads(files("pyqsc_jax").joinpath("presets.toml").read_text(encoding="utf-8"))


def _from_paper(name: str | int, **overrides: Any) -> NearAxisSolution:
    """Solve a named configuration with differentiable parameter overrides."""
    aliases: dict[str | int, str] = {
        "LandremanPaul2022QA": "precise QA",
        "LandremanPaul2022QH": "precise QH",
    }
    for i in range(1, 6):
        aliases[i] = aliases[f"5.{i}"] = f"r2 section 5.{i}"
    try:
        defaults = _paper_inputs()[aliases.get(name, name)]
    except KeyError as exc:
        raise ValueError(f"Unrecognized configuration name {name!r}") from exc
    return Qsc(**(defaults | overrides))


Qsc.from_paper = _from_paper
