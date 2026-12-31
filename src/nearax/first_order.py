"""First-order quasisymmetric and quasi-isodynamic near-axis construction."""

from dataclasses import replace
from functools import cache, partial
from math import comb
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from nearax.geometry import Axis, AxisGeometry, _axis_geometry, _qi_axis, compute_axis_geometry
from nearax.models import (
    QI_LABELS,
    NearAxisInputs,
    NearAxisSolution,
    QiFirstOrder,
    QiInputs,
    RootSolveReport,
)
from nearax.solvers import DEFAULT_ROOT_OPTIONS, RootSolveOptions, implicit_dense_root
from nearax.spectral import _untwist, even_periodic_spline

ArrayLike = Any


def sigma_from_state(
    state: ArrayLike, sigma0: ArrayLike, weights: jax.Array | None = None
) -> jax.Array:
    """Replace the state-vector iota slot by the value that gives ``sigma(0) = sigma0``.

    ``weights`` interpolate samples to ``phi = 0``; ``None`` means the first node is there.
    """

    state = jnp.asarray(state)
    if weights is not None:
        sigma0 = (sigma0 - weights[1:] @ state[1:]) / weights[0]
    return state.at[0].set(jnp.asarray(sigma0))


def _origin_weights(inputs: NearAxisInputs | QiInputs, geometry: AxisGeometry) -> jax.Array | None:
    """Trigonometric interpolation weights to ``phi = 0`` on the shifted odd QI grid."""

    if not isinstance(inputs, QiInputs):
        return None
    angle = inputs.axis.nfp * geometry.samples.phi / 2
    return jnp.sin(inputs.nphi * angle) / (inputs.nphi * jnp.sin(angle))


def _label_modes(method: str, k: int, nfp: int) -> np.ndarray:
    """Sine modes, from ``m = 0``, of the predefined Fourier labels.

    ``"simple-fourier"``: the ``k`` modes with ``a = y + O(y**(2 k + 1))`` at the minimum.
    ``"non-zone-fourier"``: the first five modes of the ``"non-zone"`` label.
    """

    if method == "simple-fourier":
        scale = -2 / (nfp * comb(2 * k, k))
        return np.array([0] + [scale * (-1) ** m / m * comb(2 * k, k + m) for m in range(1, k + 1)])
    x, weights = np.polynomial.legendre.leggauss(k + 30)
    sines = np.sin(np.pi * x[:, None] * np.arange(6))
    return np.pi / nfp * (weights * (x - x ** (2 * k + 1))) @ sines


def _qi_phase(inputs: QiInputs, geometry: AxisGeometry) -> tuple[jax.Array, jax.Array]:
    """Return ``a`` and ``1 - da/dvarphi`` of ``alpha = iotaN a + pi (1/2 - helicity)``.

    ``a`` is periodic and odd about the field minimum. An omnigenous field has
    ``da/dvarphi = 1``; the unavoidable period jump is spread near the maximum.
    """

    half_period = jnp.pi / inputs.axis.nfp
    y = geometry.varphi - half_period
    if inputs.omn_method in ("non-zone", "non-zone-smoother"):
        x, k, p = y / half_period, 2 * inputs.k_buffer, 2 * inputs.p_buffer
        # The second power cancels the second derivative at the maximum.
        ratio = k * (k + 1) / (p * (p + 1)) if inputs.omn_method == "non-zone-smoother" else 0
        jump = (x ** (k + 1) - ratio * x ** (p + 1)) / (1 - ratio)
        window = ((k + 1) * x**k - ratio * (p + 1) * x**p) / (1 - ratio)
        return y - half_period * jump, window
    if inputs.omn_method != "buffer":
        svals = inputs.label_svals
        if inputs.omn_method != "fourier":
            svals = _label_modes(inputs.omn_method, inputs.k_buffer, inputs.axis.nfp)
        modes = inputs.axis.nfp * jnp.arange(svals.size)
        angles = y[:, None] * modes
        return jnp.sin(angles) @ svals, 1 - jnp.cos(angles) @ (modes * svals)
    # Quartic buffers of width delta, joined with two continuous derivatives.
    u = jnp.clip((half_period - jnp.abs(y)) / inputs.delta, 0, 1)
    angle = y - jnp.sign(y) * half_period * (1 - 2 * u + 2 * u**3 - u**4)
    return angle, 1 - geometry.d_d_varphi @ angle


def _qi_field(inputs: QiInputs, geometry: AxisGeometry, iotaN: ArrayLike = 0.0) -> QiFirstOrder:
    nfp, helicity = inputs.axis.nfp, geometry.frame_helicity * inputs.spsi * inputs.sG
    B0, B0_slope = jax.jvp(
        inputs.field_strength, (geometry.varphi,), (jnp.ones_like(geometry.varphi),)
    )
    cosines, sines = jnp.atleast_1d(inputs.d_over_curvature), inputs.d_svals
    d_bar = jnp.cos(geometry.varphi[:, None] * nfp * jnp.arange(cosines.size)) @ cosines
    if spline_size := inputs.d_over_curvature_spline.size:
        knot = jnp.pi / nfp / (spline_size - 1)
        d_bar = d_bar + even_periodic_spline(inputs.d_over_curvature_spline, geometry.varphi / knot)
    d = d_bar * geometry.curvature + inputs.k_second_order_SS * B0_slope / B0
    d = d + jnp.sin(geometry.varphi[:, None] * nfp * jnp.arange(sines.size)) @ sines
    phase, window = _qi_phase(inputs, geometry)
    return QiFirstOrder(
        B0=B0,
        d=d,
        d_bar=d / geometry.curvature,
        alpha=iotaN * phase + jnp.pi * (0.5 - helicity),
        window=window,
    )


def _shape_and_window(
    inputs: NearAxisInputs | QiInputs, geometry: AxisGeometry
) -> tuple[jax.Array, ArrayLike]:
    """Squared amplitude ``(B0 / Bbar) (d / curvature)**2`` and the factor multiplying ``iotaN``."""

    if isinstance(inputs, QiInputs):
        qi = _qi_field(inputs, geometry)
        return qi.B0 / inputs.B0 * qi.d_bar**2, qi.window
    return inputs.etabar**2 / geometry.curvature**2, 1


def sigma_residual(
    state: ArrayLike, *, inputs: NearAxisInputs, geometry: AxisGeometry
) -> jax.Array:
    """Periodic first-order sigma-equation residual."""

    state = jnp.asarray(state)
    sigma = sigma_from_state(state, inputs.sigma0, _origin_weights(inputs, geometry))
    iota = state[0]
    return sigma_equation(sigma, iota, inputs=inputs, geometry=geometry)


def _sigma_equation_terms(
    inputs: NearAxisInputs | QiInputs, geometry: AxisGeometry
) -> tuple[jax.Array, ArrayLike, jax.Array, jax.Array]:
    """Return ``(helicity_nfp, window, static_term, forcing)`` invariant during sigma solves."""

    eta_over_curvature_squared, window = _shape_and_window(inputs, geometry)
    helicity_nfp = geometry.frame_helicity * inputs.spsi * inputs.sG * inputs.axis.nfp
    static_term = eta_over_curvature_squared**2 + 1
    G0_over_B0 = inputs.sG * geometry.abs_G0_over_B0
    forcing = (
        2
        * eta_over_curvature_squared
        * (-inputs.spsi * geometry.torsion + inputs.I2 / inputs.B0)
        * G0_over_B0
    )
    return helicity_nfp, window, static_term, forcing


def _sigma_equation_from_terms(
    sigma: jax.Array,
    iota: jax.Array,
    d_d_varphi: jax.Array,
    terms: tuple[jax.Array, ArrayLike, jax.Array, jax.Array],
) -> jax.Array:
    helicity_nfp, window, static_term, forcing = terms
    return d_d_varphi @ sigma + (iota + helicity_nfp) * window * (static_term + sigma**2) - forcing


def sigma_equation(
    sigma: ArrayLike, iota: ArrayLike, *, inputs: NearAxisInputs, geometry: AxisGeometry
) -> jax.Array:
    """Periodic sigma equation for explicit sigma, iota, and inputs."""

    return _sigma_equation_from_terms(
        jnp.asarray(sigma),
        jnp.asarray(iota),
        geometry.d_d_varphi,
        _sigma_equation_terms(inputs, geometry),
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
    weights = _origin_weights(inputs, geometry)
    terms = _sigma_equation_terms(inputs, geometry)
    d_d_varphi = geometry.d_d_varphi

    def residual_function(state: jax.Array) -> jax.Array:
        sigma = sigma_from_state(state, inputs.sigma0, weights)
        return _sigma_equation_from_terms(sigma, state[0], d_d_varphi, terms)

    state, report = implicit_dense_root(residual_function, initial_state, options=root_options)
    sigma = sigma_from_state(state, inputs.sigma0, weights)
    return sigma, state[0], report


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
    signs = inputs.sG * inputs.spsi
    if isinstance(inputs, QiInputs):
        qi = _qi_field(inputs, geometry, iotaN)
        B0, window, area = qi.B0, qi.window, inputs.B0 / qi.B0
        G0 = inputs.sG * jnp.mean(geometry.abs_G0_over_B0 * B0)
        X1c, Y1s = qi.d_bar, signs * area / qi.d_bar
        Y1c = Y1s * sigma
        tt = inputs.sG * (geometry.d_d_varphi @ B0) / geometry.abs_G0_over_B0
    else:
        qi, B0, window, area = None, inputs.B0, 1, 1
        G0 = inputs.sG * geometry.abs_G0_over_B0 * inputs.B0
        X1c = inputs.etabar / geometry.curvature
        Y1s = signs * geometry.curvature / inputs.etabar
        Y1c = signs * geometry.curvature * sigma / inputs.etabar
        tt = jnp.zeros_like(X1c)

    # The gradient does not depend on the origin of theta, so it is formed with X1s = 0.
    d_X1c_d_varphi = geometry.d_d_varphi @ X1c
    d_Y1s_d_varphi = geometry.d_d_varphi @ Y1s
    d_Y1c_d_varphi = geometry.d_d_varphi @ Y1c
    rotation = iotaN * window
    twist = signs * area * geometry.abs_G0_over_B0 * geometry.torsion
    factor = inputs.spsi * B0 / geometry.abs_G0_over_B0 / area
    tn = inputs.sG * B0 * geometry.curvature
    nt = tn
    bb = factor * (X1c * d_Y1s_d_varphi - rotation * X1c * Y1c)
    nn = factor * (d_X1c_d_varphi * Y1s + rotation * X1c * Y1c)
    bn = factor * (-twist - rotation * X1c**2)
    nb = factor * (
        d_Y1c_d_varphi * Y1s - d_Y1s_d_varphi * Y1c + twist + rotation * (Y1s**2 + Y1c**2)
    )

    X1s = jnp.zeros_like(X1c)
    if qi is not None:
        X1s, X1c = _untwist(X1s, X1c, qi.alpha)
        Y1s, Y1c = _untwist(Y1s, Y1c, qi.alpha)
    untwisting_angle = -helicity * inputs.axis.nfp * geometry.varphi
    X1s_untwisted, X1c_untwisted = _untwist(X1s, X1c, untwisting_angle)
    Y1s_untwisted, Y1c_untwisted = _untwist(Y1s, Y1c, untwisting_angle)

    p = X1s**2 + X1c**2 + Y1s**2 + Y1c**2
    q = X1s * Y1c - X1c * Y1s
    a = X1s**2 + X1c**2 - Y1s**2 - Y1c**2
    b = 2 * (X1s * Y1s + X1c * Y1c)
    is_zero = (a == 0) & (b == 0)
    discriminant = jnp.where(
        is_zero, 0.0, jnp.hypot(jnp.where(is_zero, 1.0, a), jnp.where(is_zero, 0.0, b))
    )
    elongation = (p + discriminant) / (2 * jnp.abs(q))
    mean_elongation = jnp.sum(elongation * geometry.d_l_d_phi) / jnp.sum(geometry.d_l_d_phi)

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
    L_grad_B = B0 * jnp.sqrt(2 / grad_B_frobenius_squared)
    signed_B0 = inputs.sG * (B0 if qi is None else B0[:, None])
    B_axis_cylindrical = signed_B0 * geometry.tangent_cylindrical
    B_axis = signed_B0 * geometry.tangent_cartesian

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
        qi=qi,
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
        from nearax.second_order import solve_second_order

        solution = solve_second_order(solution, attach_diagnostics=diagnostics)
    if order == 3:
        from nearax.third_order import solve_third_order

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


_QI_REQUIREMENTS = (
    "delta must lie in (0, pi/nfp]",
    "B0 must be positive and its Boozer angle must converge",
    "the axis curvature needs simple zeros at phi = 0 and pi/nfp only, an integer helicity and "
    "enough nphi to resolve the frame",
    "d/curvature must be finite and keep one sign",
    "the sigma equation must converge",
)


@partial(jax.jit, static_argnames=("root_options", "diagnostics"))
def _solve_qi(
    inputs: QiInputs, *, root_options: RootSolveOptions, diagnostics: bool = False
) -> tuple[NearAxisSolution, jax.Array]:
    if diagnostics:
        root_options = replace(root_options, exact_condition_number=True)
    geometry = _axis_geometry(inputs.axis, inputs.nphi, qi_field=inputs.field_strength)
    sigma, iota, report = solve_sigma(inputs, geometry, root_options=root_options)
    d_bar = _qi_field(inputs, geometry).d_bar
    passed = jnp.stack(
        (
            (inputs.delta > 0) & (inputs.delta <= jnp.pi / inputs.axis.nfp),
            jnp.all(jnp.isfinite(geometry.varphi)),
            geometry.diagnostics.frenet_valid,
            jnp.all(jnp.isfinite(d_bar)) & (jnp.min(d_bar) * jnp.max(d_bar) > 0),
            report.converged,
        )
    )
    # Multiplication, unlike jnp.where, carries NaN into forward and reverse derivatives.
    gate = jnp.where(jnp.all(passed), 1.0, jnp.nan)
    solution = first_order_solution(inputs, geometry, sigma * gate, iota * gate, report)
    if inputs.order >= 2:
        from nearax.second_order import solve_second_order

        solution = solve_second_order(solution, attach_diagnostics=diagnostics)
    if inputs.order == 3:
        from nearax.third_order import solve_third_order

        solution = solve_third_order(solution)
    return solution, passed


def Qic(
    rc: ArrayLike,
    zs: ArrayLike,
    nfp: int = 1,
    *,
    B0_vals: ArrayLike | None = None,
    B0_spline: ArrayLike | None = None,
    d_svals: ArrayLike = (0.0,),
    d_over_curvature: ArrayLike = 0.0,
    d_over_curvature_spline: ArrayLike = (),
    k_second_order_SS: ArrayLike = 0.0,
    omn_method: str = "non-zone",
    k_buffer: int = 1,
    p_buffer: int = 2,
    label_svals: ArrayLike | None = None,
    delta: ArrayLike | None = None,
    sigma0: ArrayLike = 0.0,
    I2: ArrayLike = 0.0,
    p2: ArrayLike = 0.0,
    X2c_vals: ArrayLike | None = None,
    X2s_vals: ArrayLike | None = None,
    X2c_spline: ArrayLike | None = None,
    X2s_spline: ArrayLike | None = None,
    qi_X2_knots: int | None = None,
    order: int | str = "r1",
    sG: int = 1,
    spsi: int = 1,
    nphi: int = 151,
    inflection_modes: tuple[int, int] = (2, 1),
    diagnostics: bool = False,
    root_options: RootSolveOptions = DEFAULT_ROOT_OPTIONS,
) -> NearAxisSolution:
    """Solve a stellarator-symmetric quasi-isodynamic configuration (``r1``, ``r2``, or ``r3``).

    ``B0 = sum B0_vals[m] cos(m nfp varphi)`` [T] is the on-axis field, with its maximum at
    ``varphi = 0``. The first-order amplitude ``d`` [1/m] is the sum of

    - ``curvature * sum d_over_curvature[m] cos(m nfp varphi)``; a scalar is a constant ratio;
    - ``curvature`` times the even spline of degree seven through ``d_over_curvature_spline``, at
      equally spaced ``varphi`` from the field maximum to the minimum, both included. More
      values than the grid resolves are not detected; stay well below ``nphi / 2``;
    - ``sum d_svals[m] sin(m nfp varphi)``, where entry 0 has no effect;
    - ``k_second_order_SS * B0' / B0``, with the derivative in ``varphi``.

    ``omn_method`` sets how the field-line label departs from omnigenity, with ``x`` the
    distance from the field minimum in half periods and ``y = pi x / nfp``:

    - ``"non-zone"``: over the whole period, as ``x**(2 k_buffer + 1)``;
    - ``"non-zone-smoother"``: also with ``x**(2 p_buffer + 1)``, so that the second derivative
      is continuous at the maximum;
    - ``"buffer"``: only within the Boozer width ``delta`` (default ``0.2 pi / nfp``) of the
      maximum;
    - ``"simple-fourier"``: ``k_buffer`` sine modes that match omnigenity to order
      ``y**(2 k_buffer)`` at the minimum; arXiv:2409.20328 suggests ``k_buffer = 5``;
    - ``"non-zone-fourier"``: the first five sine modes of ``"non-zone"``, only approximately
      omnigenous at the minimum, less so for larger ``k_buffer``;
    - ``"fourier"``: ``sum label_svals[m] sin(m nfp y)``, with required ``label_svals`` (only used
      for this method); omnigenity is the label ``y``.

    For ``order="r2"`` (or ``2``) and ``order="r3"`` (or ``3``), the second-order system is
    solved with quadratic pressure ``p2`` [Pa/m^2] and prescribed normal shaping [1/m]:

    - ``X2c = sum X2c_vals[m] sin(m nfp varphi)`` (odd in ``varphi``; entry 0 has no effect);
    - ``X2s = sum X2s_vals[m] cos(m nfp varphi)`` (even in ``varphi``; a scalar is constant).
    - ``X2c_spline`` and ``X2s_spline`` give the same profiles as splines of degree seven.
    - ``qi_X2_knots = n`` replaces all four by the splines of :func:`project_qi_X2_splines` with
      ``n`` and ``n + 1`` knots. They are fitted to the second-order QI condition, so the field is
      approximately quasi-isodynamic at second order, with the residual
      ``B2c_qi_deviation_max`` of :func:`qi_second_order_diagnostics`.

    At ``order="r1"`` (default), ``p2`` and the shaping inputs have no effect. At
    ``order >= 2``, ``beta_1_report`` records the ``(beta_1c, beta_1s)`` solve; ``order="r3"``
    adds the generalized varying-``B0`` flux-surface consistency correction. Setting
    ``diagnostics=True`` precomputes and attaches ``field_jet``, ``singularity``, and exact
    linear-system condition numbers. ``mercier_diagnostics``, ``optimize_B2c``, and
    ``plasma_current_source`` (and its on-axis plasma field/gradient/Hessian wrappers) currently
    support quasisymmetric solutions only.

    The radial cosine modes ``inflection_modes = (even, odd)`` are overwritten so that the
    curvature vanishes at ``phi = 0`` and ``pi/nfp``. ``nphi`` must be odd. Arrays,
    ``k_second_order_SS``, ``delta``, ``sigma0``, ``I2``, and ``p2`` are differentiable. An
    invalid configuration or a failed first-order solve raises ``ValueError`` (check
    ``linear_report.converged`` at ``order="r2"`` and ``"r3"``); under a JAX transformation
    ``iota``, ``sigma`` and their derivatives are NaN.
    """

    if omn_method == "fourier" and label_svals is None:
        raise ValueError("label_svals is required when omn_method='fourier'.")
    if omn_method in QI_LABELS and omn_method != "fourier" and label_svals is not None:
        raise ValueError("label_svals is only used when omn_method='fourier'.")
    canonical_order = _normalize_order(order)
    if B0_vals is not None and B0_spline is not None:
        raise ValueError("Specify either B0_vals or B0_spline, not both.")
    if B0_vals is None and B0_spline is None:
        raise ValueError("One of B0_vals or B0_spline must be provided.")
    if X2c_vals is not None and X2c_spline is not None:
        raise ValueError("Specify either X2c_vals or X2c_spline, not both.")
    if X2s_vals is not None and X2s_spline is not None:
        raise ValueError("Specify either X2s_vals or X2s_spline, not both.")
    shaping = (X2c_vals, X2s_vals, X2c_spline, X2s_spline)
    if qi_X2_knots is not None and any(value is not None for value in shaping):
        raise ValueError("qi_X2_knots computes X2c and X2s: do not prescribe them as well.")
    if B0_spline is not None:
        b0_sp = jnp.asarray(B0_spline, dtype=float)
        if b0_sp.ndim != 1 or b0_sp.size < 2:
            raise ValueError("B0_spline must be a 1D array of at least two knot values.")
    else:
        b0_sp = jnp.zeros(0, dtype=float)
    if X2c_spline is not None:
        x2c_sp = jnp.asarray(X2c_spline, dtype=float)
        if x2c_sp.ndim != 1 or x2c_sp.size < 1:
            raise ValueError("X2c_spline must be a nonempty 1D array of interior knot values.")
    else:
        x2c_sp = jnp.zeros(0, dtype=float)
    if X2s_spline is not None:
        x2s_sp = jnp.asarray(X2s_spline, dtype=float)
        if x2s_sp.ndim != 1 or x2s_sp.size < 2:
            raise ValueError("X2s_spline must be a 1D array of at least two knot values.")
    else:
        x2s_sp = jnp.zeros(0, dtype=float)
    arrays = {
        name: jnp.asarray(value, dtype=float)
        for name, value in dict(
            B0_vals=(0.0,) if B0_vals is None else B0_vals,
            B0_spline=b0_sp,
            d_svals=d_svals,
            d_over_curvature=d_over_curvature,
            d_over_curvature_spline=d_over_curvature_spline,
            k_second_order_SS=k_second_order_SS,
            label_svals=(0.0,) if label_svals is None else label_svals,
            delta=0.2 * jnp.pi / nfp if delta is None else delta,
            sigma0=sigma0,
            I2=I2,
            p2=p2,
            X2c_vals=(0.0,) if X2c_vals is None else X2c_vals,
            X2s_vals=(0.0,) if X2s_vals is None else X2s_vals,
            X2c_spline=x2c_sp,
            X2s_spline=x2s_sp,
        ).items()
    }
    for name in ("d_svals", "label_svals", "X2c_vals"):
        if arrays[name].ndim != 1 or arrays[name].size == 0:
            raise ValueError(f"{name} must be a nonempty 1D array of sine modes.")
    if arrays["B0_vals"].ndim != 1 or arrays["B0_vals"].size == 0:
        raise ValueError("B0_vals must be a nonempty 1D array of cosine modes.")
    for name in ("k_second_order_SS", "delta", "sigma0", "I2", "p2"):
        if arrays[name].ndim != 0:
            raise ValueError(f"{name} must be a scalar.")
    for name in ("d_over_curvature", "X2s_vals"):
        if arrays[name].ndim > 1 or arrays[name].shape == (0,):
            raise ValueError(f"{name} must be a scalar or a nonempty 1D array of cosine modes.")
    if arrays["d_over_curvature_spline"].ndim != 1 or arrays["d_over_curvature_spline"].size == 1:
        raise ValueError("d_over_curvature_spline must be a 1D array of at least two knot values.")
    inputs = QiInputs(
        axis=_qi_axis(
            rc=rc, zs=zs, nfp=nfp, even_mode=inflection_modes[0], odd_mode=inflection_modes[1]
        ),
        **arrays,
        omn_method=omn_method,
        k_buffer=k_buffer,
        p_buffer=p_buffer,
        order=canonical_order,
        nphi=nphi,
        sG=sG,
        spsi=spsi,
    )
    if qi_X2_knots is not None and canonical_order > 1:
        from nearax.second_order import project_qi_X2_splines

        first, _ = _solve_qi(replace(inputs, order=1), root_options=root_options)
        X2c, X2s = project_qi_X2_splines(first, n_knots_c=qi_X2_knots, n_knots_s=qi_X2_knots + 1)
        inputs = replace(inputs, X2c_spline=X2c, X2s_spline=X2s)
    solution, passed = _solve_qi(inputs, root_options=root_options, diagnostics=bool(diagnostics))
    if not isinstance(solution.iota, jax.core.Tracer):
        for requirement, satisfied in zip(_QI_REQUIREMENTS, passed.tolist(), strict=True):
            if not satisfied:
                raise ValueError(
                    f"No quasi-isodynamic solution: {requirement} (sigma residual "
                    f"{solution.root_report.residual_norm:.1e}, "
                    f"tolerance {solution.root_report.tolerance:.1e})."
                )
    return solution


@cache
def _paper_inputs() -> dict[str, dict[str, Any]]:
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10
        import tomli as tomllib
    from importlib.resources import files

    return tomllib.loads(files("nearax").joinpath("presets.toml").read_text(encoding="utf-8"))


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
