"""First-order quasi-isodynamic solve: published case, invariants, derivatives, failures.

- Plunk, Landreman & Helander, J. Plasma Phys. 85, 905850602 (2019), section 8.2 (buffered).
- Jorge et al., J. Plasma Phys. 88, 175880504 (2022): one-period axis shape, non-zone phase.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.interpolate import make_interp_spline

import nearax as nax
from nearax.plotting import surface_field_strength

BUFFER = dict(
    rc=[1.0, 0.0, -0.2],
    zs=[0.0, 0.0, 0.35],
    B0_vals=[1.0, 0.1],
    d_svals=[0.0, 1.08, 0.26, 0.46],
    omn_method="buffer",
)
NON_ZONE = dict(
    rc=[1.0, 0.0, -0.4056622889934463, 0.0, 0.07747378220100756, 0.0, -0.007803860877024245],
    zs=[0.0, 0.0, -0.24769666390049602, 0.0, 0.06767352436978152, 0.0, -0.006980621303449165]
    + [0.0, -0.0006816270917189934, 0.0, -1.4512784317099981e-05, 0.0, -2.839050532138523e-06],
    B0_vals=[1.0, 0.16915531046156507],
    d_over_curvature=0.5183783762725197,
    d_svals=[0.0, 0.003563114185517955],
    k_buffer=3,
)
CASES = pytest.mark.parametrize("case", [BUFFER, NON_ZONE], ids=["buffer", "non-zone"])


def test_plunk_landreman_helander_2019_transform():
    """PLH 2019 sec. 8.2: iota = 0.716646377954308 on the 151-point shifted grid."""

    solution = nax.Qic(**BUFFER)
    np.testing.assert_allclose(solution.iota, 0.716646377954308, rtol=1e-12)
    assert solution.helicity == -1


@pytest.mark.parametrize("B0_vals", [[1.0, 0.5], [1.0, 0.9], [1.3, 1.44, 0.3]])
def test_boozer_angle_and_transform_slope_at_a_strong_mirror(B0_vals):
    """max(B0)/min(B0) of 3, 19 and 19: dvarphi/dphi = B0 l' / <B0 l'>, and iota has a slope."""

    B0_vals = jnp.array(B0_vals)
    s = nax.Qic(**BUFFER | {"B0_vals": B0_vals})
    B0 = jnp.cos(s.varphi[:, None] * jnp.arange(B0_vals.size)) @ B0_vals
    expected = B0 * s.d_l_d_phi / jnp.mean(B0 * s.d_l_d_phi)
    slope = 1 + s.geometry.d_d_phi @ (s.varphi - s.phi)
    np.testing.assert_allclose(slope, expected, rtol=0, atol=1e-11, equal_nan=False)

    transform = jax.jit(lambda c: nax.Qic(**BUFFER | {"B0_vals": B0_vals.at[1].set(c)}).iota)
    c, step = B0_vals[1], 1e-5
    difference = (transform(c + step) - transform(c - step)) / (2 * step)
    np.testing.assert_allclose(jax.grad(transform)(c), difference, rtol=1e-6, equal_nan=False)


def test_second_derivatives_through_reverse_mode():
    """Forward over reverse mode equals forward over forward for Qsc and Qic."""

    def quasisymmetric(etabar):
        return nax.Qsc(rc=[1, 0.045], zs=[0, -0.045], nfp=3, etabar=etabar, nphi=31).iota

    def quasi_isodynamic(mirror):
        return nax.Qic(**BUFFER | {"B0_vals": jnp.stack([1.0, mirror]), "nphi": 61}).iota

    for function, x in ((quasisymmetric, 0.9), (quasi_isodynamic, 0.2)):
        reverse = jax.jit(jax.jacfwd(jax.grad(function)))(x)
        forward = jax.jit(jax.jacfwd(jax.jacfwd(function)))(x)
        np.testing.assert_allclose(reverse, forward, rtol=1e-9, equal_nan=False)


def test_amplitude_inputs_match_their_definitions():
    """d/curvature as a cosine series and as a spline, and the term in B0'/B0."""

    base = NON_ZONE | {"nphi": 61, "d_svals": [0.0]}
    s = nax.Qic(**base | {"d_over_curvature": [0.5, 0.06, -0.02], "k_second_order_SS": 0.03})
    slope = jnp.sin(s.varphi) * -NON_ZONE["B0_vals"][1]
    expected = 0.5 + 0.06 * jnp.cos(s.varphi) - 0.02 * jnp.cos(2 * s.varphi)
    expected += 0.03 * slope / (s.B0 * s.curvature)
    np.testing.assert_allclose(s.d_bar, expected, rtol=1e-12)

    for values in ([0.5, 0.6], [0.5, 0.52, 0.45, 0.6, 0.55]):
        s = nax.Qic(**base | {"d_over_curvature": 0.0, "d_over_curvature_spline": values})
        knots = np.linspace(0, 2 * np.pi, 2 * len(values) - 1)
        spline = make_interp_spline(knots, values + values[-2::-1], k=7, bc_type="periodic")
        np.testing.assert_allclose(s.d_bar, spline(s.varphi), rtol=1e-11)

    # Multi-period (nfp = 2) scaling for cosine modes, spline knots, and B0'/B0.
    s2 = nax.Qic(
        **WELLS
        | {
            "nphi": 61,
            "B0_vals": [1.0, 0.1, 0.02],
            "d_over_curvature": [0.5, 0.04],
            "d_over_curvature_spline": [0.02, -0.01, 0.03],
            "k_second_order_SS": 0.02,
        }
    )
    knots2 = np.linspace(0, np.pi, 5)
    vals2 = [0.02, -0.01, 0.03]
    spline2 = make_interp_spline(knots2, vals2 + vals2[-2::-1], k=7, bc_type="periodic")
    slope2 = -2 * 0.1 * jnp.sin(2 * s2.varphi) - 4 * 0.02 * jnp.sin(4 * s2.varphi)
    expected2 = 0.5 + 0.04 * jnp.cos(2 * s2.varphi) + spline2(s2.varphi)
    expected2 = expected2 + 0.02 * slope2 / (s2.B0 * s2.curvature)
    np.testing.assert_allclose(s2.d_bar, expected2, rtol=1e-11)

    scalar = nax.Qic(**base)
    constant = [NON_ZONE["d_over_curvature"]] * 4
    spline = nax.Qic(**base | {"d_over_curvature": 0.0, "d_over_curvature_spline": constant})
    np.testing.assert_allclose(spline.iota, scalar.iota, rtol=1e-11)


def test_amplitude_inputs_have_derivatives():
    """The transform follows the spline values, the series and the B0' term."""

    def transform(x):
        return nax.Qic(
            **BUFFER | {"nphi": 61},
            d_over_curvature=x[:2],
            d_over_curvature_spline=x[2:5],
            k_second_order_SS=x[5],
        ).iota

    x = jnp.asarray([0.02, 0.01, 0.03, 0.05, 0.04, 0.02])
    step = 1e-5
    difference = [
        (transform(x + step * e) - transform(x - step * e)) / (2 * step) for e in jnp.eye(6)
    ]
    assert np.abs(difference).min() > 1e-3
    np.testing.assert_allclose(jax.grad(transform)(x), difference, rtol=1e-6)

    # Traced Python sequences (list and tuple) must also work under jit(grad(...)).
    for wrap in (list, tuple):
        fn = jax.jit(
            lambda v, wrap=wrap: (
                nax.Qic(
                    **(BUFFER | {"nphi": 61, "d_svals": wrap([0.0, 1.08, v[2]])}),
                    d_over_curvature=wrap([0.02, v[0]]),
                    d_over_curvature_spline=wrap([0.03, v[1], 0.04]),
                    k_second_order_SS=v[3],
                ).iota
            )
        )
        v0 = jnp.asarray([0.01, 0.05, 0.26, 0.02])
        fd = [(fn(v0 + step * e) - fn(v0 - step * e)) / (2 * step) for e in jnp.eye(4)]
        np.testing.assert_allclose(jax.jit(jax.grad(fn))(v0), fd, rtol=1e-6)


@CASES
def test_flux_area_and_transform_for_all_signs(case):
    """X1c Y1s - X1s Y1c = sG spsi Bbar/B0, and iota is odd in each of the two signs."""

    case = case | {"nphi": 101}
    reference = nax.Qic(**case)
    for sG, spsi in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        s = nax.Qic(**case, sG=sG, spsi=spsi)
        area = sG * spsi * case["B0_vals"][0] / s.B0
        np.testing.assert_allclose(s.X1c * s.Y1s - s.X1s * s.Y1c, area, rtol=1e-12)
        untwisted = s.X1c_untwisted * s.Y1s_untwisted - s.X1s_untwisted * s.Y1c_untwisted
        np.testing.assert_allclose(untwisted, area, rtol=1e-12)
        np.testing.assert_allclose(s.iota, sG * spsi * reference.iota, rtol=1e-11)
        np.testing.assert_allclose(s.elongation, reference.elongation, rtol=1e-10)
        np.testing.assert_allclose(jnp.linalg.norm(s.B_axis, axis=-1), s.B0, rtol=1e-13)


@CASES
def test_current_and_flux_reversal(case):
    """Reversing theta negates I2, spsi and iota; the current alone changes |iota|."""

    case = case | {"nphi": 101}
    forward = nax.Qic(**case, I2=0.05)
    backward = nax.Qic(**case, I2=-0.05, spsi=-1)
    np.testing.assert_allclose(backward.iota, -forward.iota, rtol=1e-11)
    np.testing.assert_allclose(backward.elongation, forward.elongation, rtol=1e-10)
    assert abs(nax.Qic(**case, I2=-0.05).iota - forward.iota) > 1e-3


@CASES
def test_published_sigma_equation_and_initial_value(case):
    """Sigma equation of PLH 2019 (sec. 7) with alpha' taken from the returned field-line label."""

    s = nax.Qic(**case, I2=0.02, sigma0=0.1, nphi=201)
    b, slope = s.B0 / case["B0_vals"][0], s.iotaN - s.d_d_varphi @ s.alpha
    drive = 2 * b * s.d_bar**2 * (0.02 / case["B0_vals"][0] - s.torsion) * s.G0 / s.B0
    residual = s.d_d_varphi @ s.sigma + slope * (1 + s.sigma**2 + (b * s.d_bar**2) ** 2) - drive
    # The non-zone label has a jump in its second derivative at the field maximum.
    assert jnp.max(jnp.abs(residual[5:-5])) < (1e-11 if case is BUFFER else 2e-2)
    mode = jnp.fft.fftfreq(201, 1 / 201)
    origin = jnp.exp(-1j * mode * s.phi[0]) @ jnp.fft.fft(s.sigma) / 201
    np.testing.assert_allclose(origin, 0.1, atol=1e-12)


def test_field_is_omnigenous_outside_the_buffers():
    """|B| - B0 on a field line is odd about the minimum there, so well widths are equal."""

    s = nax.Qic(**BUFFER, delta=0.5)
    y = s.varphi - jnp.pi
    label = s.alpha - s.iotaN * y
    inside = jnp.abs(y) < jnp.pi - 0.5
    np.testing.assert_allclose(label[inside], jnp.pi * (0.5 - s.helicity), atol=1e-12)
    assert jnp.max(jnp.abs(label - label[75])) > 0.1
    theta = jnp.linspace(0, 2 * jnp.pi, 12, endpoint=False)[:, None]
    alpha = s.alpha + (s.iota - s.iotaN) * s.varphi
    np.testing.assert_allclose(
        surface_field_strength(s, radius=0.05, ntheta=12)[:, :-1],
        s.B0 * (1 + 0.05 * s.d * jnp.cos(theta - alpha)),
        rtol=1e-13,
    )


def test_buffered_solution_and_vacuum_gradient_converge():
    """iota converges faster than second order; grad B becomes trace-free and symmetric."""

    solutions = [nax.Qic(**BUFFER, nphi=n) for n in (51, 101, 201, 401)]
    iota = np.array([s.iota for s in solutions])
    errors = np.abs(iota[:3] - iota[3])
    assert np.all(errors[1:] < errors[:-1] / 4) and errors[2] < 1e-7
    gradients = [s.grad_B_axis for s in solutions[1:]]
    trace = [jnp.max(jnp.abs(jnp.trace(g, axis1=1, axis2=2))) for g in gradients]
    curl = [jnp.max(jnp.abs(g - jnp.swapaxes(g, 1, 2))) for g in gradients]
    assert max(trace) < 1e-7
    assert curl[1] < curl[0] / 3 and curl[2] < curl[1] / 3 and curl[2] < 5e-5


def _field_line_transform(s):
    """iota from linearised field lines over one period: grad B, B0 and arc length only (sG = 1).

    The one-period map of transverse displacements is conjugate to a rotation by
    2 pi iota / nfp. Its trace and orientation give that angle modulo 2 pi, and the lifted angle
    of one displacement, always within pi of it, gives the multiple.
    """

    fine = lambda f: np.fft.irfft(np.fft.rfft(f, axis=0), 4 * len(f), axis=0) * 4  # noqa: E731
    gradient = np.swapaxes(s.grad_B_axis_cylindrical, 1, 2)
    matrix = gradient * np.asarray(s.d_l_d_phi / s.B0)[:, None, None]
    matrix = fine(matrix) + np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 0]])  # rotating e_R, e_phi
    # Transverse frame from e_R: it does not link the axis, so angles in it count iota.
    tangent = fine(np.asarray(s.geometry.tangent_cylindrical))
    first = np.array([1, 0, 0]) - tangent[:, :1] * tangent
    first /= np.linalg.norm(first, axis=1)[:, None]
    frame = np.stack((first, np.cross(tangent, first)), axis=1)
    h = 4 * np.pi / s.nfp / len(matrix)  # fourth-order Runge-Kutta over pairs of nodes
    x, angles = frame[0].T, [0.0]
    for i in range(0, len(matrix), 2):
        a, b, c = matrix[i], matrix[i + 1], matrix[(i + 2) % len(matrix)]
        k1 = a @ x
        k2 = b @ (x + h / 2 * k1)
        k3 = b @ (x + h / 2 * k2)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + c @ (x + h * k3))
        period_map = frame[(i + 2) % len(matrix)] @ x
        angles.append(np.arctan2(period_map[1, 0], period_map[0, 0]))
    np.testing.assert_allclose(np.linalg.det(period_map), 1, atol=1e-3)
    angle = np.sign(period_map[1, 0]) * np.arccos(np.trace(period_map) / 2)
    turns = np.rint((np.unwrap(angles)[-1] - angle) / (2 * np.pi))
    return s.nfp * (angle / (2 * np.pi) + turns)


@pytest.mark.parametrize("omn_method", ["buffer", "non-zone"])
@pytest.mark.parametrize(
    "nfp,rc2,zs2,d_bar", [(2, 0.05, 0.1, 0.3), (2, 0.05, -0.2, 0.5), (3, 0.02, 0.05, 0.4)]
)
def test_several_field_periods(omn_method, nfp, rc2, zs2, d_bar):
    """iota equals the field-line rotation, and |B| is omnigenous in each of the nfp wells."""

    s = nax.Qic(
        rc=[1.0, 0.0, rc2, 0.0],
        zs=[0.0, 0.0, zs2, 0.0],
        nfp=nfp,
        B0_vals=[1.0, 0.1],
        d_svals=[0.0, 0.1],
        d_over_curvature=d_bar,
        omn_method=omn_method,
        delta=0.3,
        nphi=201,
    )
    tolerance = 1e-6 if omn_method == "buffer" else 5e-5
    np.testing.assert_allclose(s.iota, _field_line_transform(s), atol=tolerance)
    # |B| - B0 = r B0 d cos(theta0 - phase) on a field line; d is odd about the minimum y = 0.
    y = np.asarray(s.varphi) - np.pi / nfp
    phase = np.unwrap(np.arctan2(s.X1s_untwisted, s.X1c_untwisted)) - s.iota * s.varphi
    if omn_method == "buffer":
        inside = np.abs(y) < np.pi / nfp - 0.3
        np.testing.assert_allclose(phase[inside], phase[100], atol=1e-11)
    else:
        departure = -s.iotaN * np.pi / nfp * (nfp * y / np.pi) ** 3
        np.testing.assert_allclose(phase - departure, (phase - departure)[100], atol=1e-11)


WELLS = dict(rc=[1.0, 0, 0.05], zs=[0.0, 0, -0.2], nfp=2, B0_vals=[1.0, 0.1], d_over_curvature=0.5)


def _label(omn_method, **options):
    """The label a(y), equal to y for an omnigenous field, y = varphi - pi/nfp, and iota."""

    s = nax.Qic(**WELLS, omn_method=omn_method, **options, nphi=201)
    label = (s.alpha - jnp.pi * (0.5 - s.helicity)) / s.iotaN
    return np.asarray(s.varphi) - np.pi / 2, np.asarray(label), s


@pytest.mark.parametrize(
    "options",
    [
        dict(omn_method="non-zone-smoother", k_buffer=1, p_buffer=2),
        dict(omn_method="non-zone-fourier", k_buffer=2),
        dict(omn_method="simple-fourier", k_buffer=3),
        dict(omn_method="fourier", label_svals=[0.0, 0.6, -0.1]),
    ],
    ids=lambda options: options["omn_method"],
)
def test_labels_give_the_field_line_transform(options):
    """iota equals the rotation of the field lines about the axis."""

    *_, s = _label(**options)
    np.testing.assert_allclose(s.iota, _field_line_transform(s), atol=1e-8)


def test_labels_have_their_defining_smoothness():
    """Contact with a = y at the minimum, curvature at the maximum, and projected modes."""

    half = np.pi / 2
    for k in (1, 2, 3):
        y, label, _ = _label("simple-fourier", k_buffer=k)
        near = (np.abs(y) > 0.05) & (np.abs(y) < 0.3)
        order = np.polyfit(np.log(np.abs(y[near])), np.log(np.abs(label - y)[near]), 1)[0]
        np.testing.assert_allclose(order, 2 * k + 1, atol=0.1)

    # Next to the maximum a is odd in e = pi/nfp - y, plus an e**2 term unless a'' vanishes.
    quadratic = {}
    for method in ("non-zone", "non-zone-smoother"):
        y, label, _ = _label(method, k_buffer=1, p_buffer=2)
        e = half - y[y > half - 0.3]
        quadratic[method] = np.linalg.lstsq(np.vander(e, 6)[:, :-1], label[-e.size :])[0][-2]
    np.testing.assert_allclose(quadratic["non-zone"], -3 / half, rtol=1e-6)
    np.testing.assert_allclose(quadratic["non-zone-smoother"], 0, atol=1e-6)

    for k in (1, 3):
        y, full, s = _label("non-zone", k_buffer=k)
        _, truncated, _ = _label("non-zone-fourier", k_buffer=k)
        weights = np.asarray(s.geometry.d_varphi_d_phi) * 2 / 201
        sines = np.sin(2 * y[:, None] * np.arange(1, 9))
        expected = np.where(np.arange(1, 9) <= 5, (full * weights) @ sines, 0)
        np.testing.assert_allclose((truncated * weights) @ sines, expected, atol=1e-5)


def test_label_modes_are_inputs_with_derivatives():
    """A one-mode label is the k = 1 case, and iota is differentiable in the modes."""

    np.testing.assert_allclose(
        _label("fourier", label_svals=[0.0, 0.5])[1], _label("simple-fourier", k_buffer=1)[1]
    )
    case = WELLS | dict(omn_method="fourier", nphi=61)
    function = jax.jit(lambda modes: nax.Qic(**case, label_svals=modes).iota)
    modes, v, step = jnp.array([0.0, 0.6, -0.1]), jnp.array([0.0, 1.0, 0.7]), 1e-5
    difference = (function(modes + step * v) - function(modes - step * v)) / (2 * step)
    np.testing.assert_allclose(jax.grad(function)(modes) @ v, difference, rtol=1e-7)

    # Traced Python sequences (list and tuple) must also work under jit(grad(...)).
    for wrap in (lambda x: [0.0, x], lambda x: (0.0, x)):
        scalar_fn = jax.jit(lambda x, wrap=wrap: nax.Qic(**case, label_svals=wrap(x)).iota)
        x0 = 0.5
        fd = (scalar_fn(x0 + step) - scalar_fn(x0 - step)) / (2 * step)
        np.testing.assert_allclose(jax.jit(jax.grad(scalar_fn))(x0), fd, rtol=1e-7)


def test_qi_inputs_legacy_positional_constructor_defaults():
    """Old positional QiInputs calls without newer trailing fields keep working."""

    axis = nax.Qic(**WELLS, nphi=61).inputs.axis
    inputs = nax.QiInputs(
        axis,
        jnp.asarray(WELLS["B0_vals"], dtype=float),
        jnp.zeros(1),
        jnp.asarray(WELLS["d_over_curvature"], dtype=float),
        jnp.asarray(0.2 * jnp.pi / WELLS["nfp"]),
        jnp.asarray(0.0),
        jnp.asarray(0.0),
        "non-zone",
        1,
        61,
        1,
        1,
    )
    np.testing.assert_array_equal(inputs.label_svals, jnp.zeros(1))
    assert inputs.p_buffer == 2
    assert inputs.d_over_curvature_spline.shape == (0,)
    np.testing.assert_array_equal(inputs.k_second_order_SS, jnp.asarray(0.0))


def _iota(x, case):
    names = dict(rc=x[:7], zs=x[7:20], B0_vals=x[20:22], d_svals=x[22:26])
    scalars = dict(d_over_curvature=x[26], delta=x[27], sigma0=x[28], I2=x[29])
    fixed = {name: case[name] for name in ("omn_method", "k_buffer") if name in case}
    return nax.Qic(**names, **scalars, **fixed, nphi=61).iota


@CASES
def test_transform_derivatives_match_finite_differences(case):
    """JVP == VJP == central difference for all traced inputs."""

    pad = lambda name, n: np.pad(np.asarray(case[name], float), (0, n - len(case[name])))  # noqa: E731
    x = np.concatenate(
        [pad("rc", 7), pad("zs", 13), case["B0_vals"], pad("d_svals", 4)]
        + [[case.get("d_over_curvature", 0.0), 0.6, 0.05, 0.02]]
    )
    function = jax.jit(lambda x: _iota(x, case))
    gradient = jax.jit(jax.grad(function))(x)
    step = 1e-6
    mode = np.r_[np.arange(7), np.arange(13), np.zeros(10)]
    for part in (slice(0, 20), slice(20, 26), slice(26, 30)):
        v = np.zeros(30)
        v[part] = (np.cos(np.arange(30)) / (1 + mode**3))[part]
        difference = (function(x + step * v) - function(x - step * v)) / (2 * step)
        np.testing.assert_allclose(jax.jvp(function, (x,), (v,))[1], gradient @ v, rtol=1e-9)
        np.testing.assert_allclose(gradient @ v, difference, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize(
    "overrides,message",
    [
        ({"root_options": nax.RootSolveOptions(max_steps=1)}, "sigma equation"),
        ({"d_svals": [0.0, 0.1, 0.9]}, "d/curvature"),
        ({"d_svals": [0.0]}, "d/curvature"),
        ({"B0_vals": [1.0, 1.1]}, "B0 must be positive"),
        ({"delta": 4.0}, "delta"),
        ({"zs": [0.0]}, "curvature needs simple zeros"),
    ],
)
def test_failures_raise_eagerly_and_are_nan_under_transformations(overrides, message):
    """No failed solve returns a finite iota or a finite derivative of it."""

    case = BUFFER | {"nphi": 61} | overrides
    with pytest.raises(ValueError, match=message):
        nax.Qic(**case)
    zs, field = jnp.array(case["zs"]), jnp.array(case["B0_vals"])
    function = lambda z, b: nax.Qic(**(case | {"zs": z, "B0_vals": b})).iota  # noqa: E731
    value, gradient = jax.jit(jax.value_and_grad(function, argnums=(0, 1)))(zs, field)
    assert jnp.isnan(value) and all(jnp.isnan(g).any() for g in gradient)
    value, tangent = jax.jvp(function, (zs, field), (jnp.ones_like(zs), jnp.ones_like(field)))
    assert jnp.isnan(value) and jnp.isnan(tangent)


def test_inputs_and_unsupported_outputs_are_rejected():
    for overrides, message in (
        ({"sG": 0}, "sG"),
        ({"omn_method": "none"}, "omn_method"),
        ({"k_buffer": 0}, "k_buffer"),
        ({"omn_method": "non-zone-smoother", "p_buffer": 1}, "must differ"),
        ({"omn_method": "fourier"}, "label_svals is required"),
        ({"omn_method": "buffer", "label_svals": [0.0, 0.5]}, "only used when"),
        ({"omn_method": "fourier", "label_svals": 0.5}, "label_svals"),
        ({"d_over_curvature": [[0.5]]}, "d_over_curvature must"),
        ({"d_over_curvature": []}, "d_over_curvature must"),
        ({"d_over_curvature_spline": [0.5]}, "at least two"),
        ({"d_over_curvature_spline": 0.5}, "at least two"),
        ({"d_svals": 0.5}, "d_svals must"),
        ({"k_second_order_SS": np.ones(151)}, "k_second_order_SS must be a scalar"),
        ({"delta": [0.2]}, "delta must be a scalar"),
        ({"nphi": 60}, "odd nphi"),
        ({"inflection_modes": (1, 2)}, "even and odd"),
    ):
        with pytest.raises(ValueError, match=message):
            nax.Qic(**(BUFFER | overrides))
    solution = nax.Qic(**BUFFER, nphi=61)
    assert solution.order == "r1" and not solution.lasym
    assert not hasattr(solution, "etabar")


@CASES
def test_exported_boundary_encloses_the_flux_tube_volume(case):
    """Pappus: centred ellipses of area pi r^2 Bbar/B0 enclose V = pi r^2 Bbar int dl/B0.

    The volume comes from the VMEC coefficients alone, V = (1/2) int R^2 (dZ/dtheta) dtheta dphi.
    """

    radius = 0.02
    s = nax.Qic(**case, nphi=201)
    errors = []
    for mpol, ntor in ((4, 12), (8, 60)):
        b = nax.vmec_boundary(s, radius, ntheta=40, mpol=mpol, ntor=ntor)
        assert bool(b.toroidal_angle_converged)
        m, n = np.arange(mpol + 1), np.arange(-ntor, ntor + 1)
        theta, phi = 2 * np.pi * np.arange(32) / 32, 2 * np.pi * np.arange(256) / 256
        angle = m[:, None, None] * theta[:, None] - n[:, None, None, None] * phi
        R = np.einsum("nm,nmtp", b.RBC, np.cos(angle))
        dZ = np.einsum("nm,nmtp", b.ZBS * m, np.cos(angle))
        volume = 2 * np.pi**2 * np.mean(R**2 * dZ)
        lengths = s.d_l_d_phi * case["B0_vals"][0] / s.B0
        expected = 2 * np.pi**2 * radius**2 * float(jnp.mean(lengths))
        errors.append(abs(abs(volume) / expected - 1))
    assert errors[1] < 5e-6
    assert errors[1] < 0.01 * errors[0]


def test_vmec_input_of_a_quasi_isodynamic_field(tmp_path):
    """PHIEDGE = pi r^2 Bbar, CURTOR = 2 pi r^2 I2 / mu0 and zero pressure."""

    export = nax.to_vmec(nax.Qic(**BUFFER, nphi=61, I2=0.05), tmp_path / "input.qi", r=0.02)
    assert not export.lasym and export.pressure_axis == 0
    np.testing.assert_allclose((export.phiedge, export.curtor), (4e-4 * np.pi, 100.0), rtol=1e-12)
    assert "omn_method = buffer" in export.path.read_text()


def test_even_spline_smoothness_and_endpoint_matching():
    """Degree-7 even periodic spline interpolates knots, is even at endpoints, and is C^2 smooth."""

    from nearax.spectral import even_periodic_spline as _even_spline

    values = jnp.asarray([0.50, 0.54, 0.46, 0.58, 0.52])
    knots = jnp.arange(values.size, dtype=float)
    np.testing.assert_allclose(_even_spline(values, knots), values, rtol=1e-12, atol=1e-12)

    # Even symmetry at both endpoints (varphi = 0 and varphi = pi / nfp): first derivative vanishes.
    slope = jax.vmap(jax.grad(lambda t: _even_spline(values, jnp.atleast_1d(t))[0]))
    curv = jax.vmap(jax.grad(lambda t: slope(jnp.atleast_1d(t))[0]))
    np.testing.assert_allclose(slope(jnp.asarray([0.0, float(values.size - 1)])), 0.0, atol=1e-11)

    # C^2 continuity across interior knots.
    eps = 1e-5
    left = curv(knots[1:-1] - eps)
    right = curv(knots[1:-1] + eps)
    np.testing.assert_allclose(left, right, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize(
    "overrides",
    [
        dict(omn_method="non-zone-smoother", k_buffer=2, p_buffer=3),
        dict(omn_method="simple-fourier", k_buffer=5),
        dict(omn_method="non-zone-fourier", k_buffer=2),
        dict(omn_method="fourier", label_svals=[0.0, 0.45, -0.12, 0.03]),
    ],
)
def test_smooth_label_modes_grad_parity(overrides):
    """jax.grad matches central finite differences for all smooth QI label modes."""

    def fn(d_bar):
        return nax.Qic(**(NON_ZONE | {"nphi": 61, "d_over_curvature": d_bar} | overrides)).iota

    d0, h = 0.52, 1e-5
    fd = (float(fn(d0 + h)) - float(fn(d0 - h))) / (2 * h)
    np.testing.assert_allclose(float(jax.grad(fn)(d0)), fd, rtol=1e-6)
