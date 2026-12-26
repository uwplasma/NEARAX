"""Magnetic-axis parametrization and Frenet geometry."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from nearax import Axis
from nearax.geometry import _qi_axis, compute_axis_geometry, evaluate_axis


def test_axis_coefficients_are_normalized_and_round_trip():
    """Coefficient arrays are zero-padded, dofs round-trip, and the symmetry residual is exact."""

    axis = Axis(rc=[1.0, 0.2, -0.01], rs=[0.0, 0.03], zc=[0.1], zs=[0.0, -0.15], nfp=5)

    assert axis.nfourier == 3
    np.testing.assert_array_equal(axis.rs, [0.0, 0.03, 0.0])
    np.testing.assert_array_equal(axis.zc, [0.1, 0.0, 0.0])
    np.testing.assert_allclose(axis.stellarator_symmetry_residual, 0.1)
    rebuilt = Axis.from_dofs(axis.dofs, nfp=axis.nfp)
    assert rebuilt.nfp == axis.nfp
    np.testing.assert_array_equal(rebuilt.dofs, axis.dofs)
    np.testing.assert_allclose(axis.with_dofs(axis.dofs.at[0].add(0.2)).rc[0], 1.2)


def test_general_axis_matches_closed_form_derivatives():
    """R, Z and their phi derivatives match the hand-differentiated Fourier series."""

    axis = Axis(rc=[1.2, 0.3], rs=[0.0, -0.11], zc=[0.2, 0.04], zs=[0.0, 0.17], nfp=3)
    phi = jnp.array([0.0, 0.13, 0.51])
    samples = evaluate_axis(axis, phi)
    angle = 3 * phi

    np.testing.assert_allclose(samples.R, 1.2 + 0.3 * jnp.cos(angle) - 0.11 * jnp.sin(angle))
    np.testing.assert_allclose(samples.Z, 0.2 + 0.04 * jnp.cos(angle) + 0.17 * jnp.sin(angle))
    np.testing.assert_allclose(samples.d_R_d_phi, -0.9 * jnp.sin(angle) - 0.33 * jnp.cos(angle))
    np.testing.assert_allclose(samples.d_Z_d_phi, -0.12 * jnp.sin(angle) + 0.51 * jnp.cos(angle))
    np.testing.assert_allclose(samples.d2_R_d_phi2, -2.7 * jnp.cos(angle) + 0.99 * jnp.sin(angle))
    np.testing.assert_allclose(samples.d3_Z_d_phi3, 1.08 * jnp.sin(angle) - 4.59 * jnp.cos(angle))


def test_circular_axis_geometry_is_analytic():
    """A planar circle has length 2 pi R, curvature 1/R, zero torsion and a fixed frame."""

    major_radius = 2.0
    nphi = 31
    geometry = compute_axis_geometry(Axis(rc=[major_radius], zs=[0.0]), nphi=nphi)

    np.testing.assert_allclose(geometry.axis_length, 2 * jnp.pi * major_radius, rtol=2e-14)
    np.testing.assert_allclose(geometry.curvature, 1 / major_radius, rtol=2e-14)
    np.testing.assert_allclose(geometry.torsion, 0.0, atol=2e-14)
    np.testing.assert_allclose(geometry.varphi, geometry.samples.phi, rtol=2e-14, atol=2e-14)
    for vector, expected in (
        (geometry.tangent_cylindrical, [0.0, 1.0, 0.0]),
        (geometry.normal_cylindrical, [-1.0, 0.0, 0.0]),
        (geometry.binormal_cylindrical, [0.0, 0.0, 1.0]),
    ):
        np.testing.assert_allclose(vector, jnp.tile(jnp.array(expected), (nphi, 1)), atol=2e-14)
    assert int(geometry.frame_helicity) == 0
    assert bool(geometry.diagnostics.frenet_valid)


def test_frenet_frame_is_right_handed_and_orthonormal():
    """(t, n, b) is orthonormal with determinant +1 on a nonplanar axis."""

    geometry = compute_axis_geometry(Axis(rc=[1.0, 0.045], zs=[0.0, -0.045], nfp=3), nphi=31)
    frame = jnp.stack(
        (geometry.tangent_cartesian, geometry.normal_cartesian, geometry.binormal_cartesian),
        axis=-2,
    )
    gram = frame @ jnp.swapaxes(frame, -1, -2)

    np.testing.assert_allclose(gram, jnp.broadcast_to(jnp.eye(3), gram.shape), atol=2e-13)
    np.testing.assert_allclose(jnp.linalg.det(frame), 1.0, rtol=2e-13)
    assert geometry.diagnostics.maximum_frame_orthogonality_error < 1e-12


def test_axis_length_gradient_matches_finite_difference():
    """d(axis length)/d(rc1) from autodiff agrees with a central difference."""

    def length(rc1):
        axis = Axis(rc=jnp.array([1.0, rc1]), zs=jnp.array([0.0, -0.045]), nfp=3)
        return compute_axis_geometry(axis, nphi=31).axis_length

    step = 1e-5
    finite_difference = (length(0.045 + step) - length(0.045 - step)) / (2 * step)
    np.testing.assert_allclose(jax.grad(length)(0.045), finite_difference, rtol=2e-8)


def test_degenerate_axis_is_flagged_and_inputs_are_validated():
    """A zero-radius axis reports invalid Frenet/cylindrical data; bad inputs raise."""

    geometry = compute_axis_geometry(Axis(rc=[0.0], zs=[0.0]), nphi=15)
    assert not bool(geometry.diagnostics.frenet_valid)
    assert not bool(geometry.diagnostics.cylindrical_coordinates_valid)
    np.testing.assert_allclose(geometry.diagnostics.minimum_speed, 0.0)

    with pytest.raises(ValueError, match="nphi"):
        compute_axis_geometry(Axis(rc=[1.0], zs=[0.0]), nphi=2)
    for kwargs, message in (
        (dict(rc=[1.0], zs=[0.0], nfp=0), "positive integer"),
        (dict(rc=[1.0], zs=[0.0], nfp=True), "positive integer"),
        (dict(rc=[[1.0]], zs=[0.0]), "one-dimensional"),
        (dict(rc=[], zs=[]), "At least one"),
    ):
        with pytest.raises(ValueError, match=message):
            Axis(**kwargs)
    with pytest.raises(ValueError, match="divisible by 4"):
        Axis.from_dofs(jnp.arange(5.0), nfp=1)


def test_signed_qi_frame_and_boozer_map():
    """Plunk QI axis with inflections at zero and pi, sampled off the zeros."""
    from nearax.geometry import _axis_geometry
    from nearax.spectral import fourier_interpolate

    axis = _qi_axis(rc=[1, 0, 0], zs=[0, 0, 0.35], nfp=1, even_mode=2, odd_mode=1)
    geom = _axis_geometry(axis, 151, qi_field=lambda x: 1 + 0.1 * jnp.cos(x))
    phi = geom.samples.phi
    offset = geom.varphi - phi
    np.testing.assert_allclose(fourier_interpolate(offset, -phi[0]), 0, atol=1e-14)
    np.testing.assert_allclose(1 + geom.d_d_phi @ offset, geom.d_varphi_d_phi, atol=1e-12)
    field = 1 + 0.1 * jnp.cos(geom.varphi)
    np.testing.assert_allclose(geom.abs_G0_over_B0 * field, 1.1466330046641546, atol=1e-13, rtol=0)
    np.testing.assert_array_equal(geom.curvature > 0, phi < jnp.pi)
    assert geom.frame_helicity == -1
    assert geom.diagnostics.minimum_curvature > 0
    assert geom.diagnostics.maximum_frame_orthogonality_error < 1e-12
    assert geom.diagnostics.minimum_frame_determinant > 1 - 1e-12


def test_qi_axis_and_field_gradient():
    from nearax.geometry import _axis_geometry

    def observable(x):
        axis = Axis(rc=[1, 0, -0.2], zs=jnp.array([0, 0, x[0]]))
        g = _axis_geometry(axis, 61, qi_field=lambda a: 1 + x[1] * jnp.cos(a))
        return g.varphi[11] + g.normal_cylindrical[10, 0] + g.curvature[-8]

    x = jnp.array([0.35, 0.1])
    grad = jax.jit(jax.grad(observable))(x)
    h = 1e-5
    fd = [(observable(x + d) - observable(x - d)) / (2 * h) for d in h * jnp.eye(2)]
    np.testing.assert_allclose(grad, fd, rtol=1e-7, atol=1e-9)


def test_qi_grid_and_map_validity():
    from nearax.geometry import _axis_geometry

    axis = Axis(rc=[1, 0, -0.2], zs=[0, 0, 0.35])
    for n, shift in [(60, 1 / 3), (61, 0), (61, 0.5)]:
        with pytest.raises(ValueError, match="odd nphi"):
            _axis_geometry(axis, n, phi_shift=shift, qi_field=jnp.ones_like)
    for a in (-1.0, 0.995):  # negative field; iteration that does not converge
        g = _axis_geometry(
            axis, 61, qi_field=lambda x, a=a: a + jnp.cos(x) if a < 0 else 1 + a * jnp.cos(x)
        )
        assert jnp.isnan(g.varphi).all()
        assert jnp.isnan(g.d_varphi_d_phi).all()


def test_shifted_boozer_map_with_sine_field():
    """Integrate dvarphi/(1 + a sin(nfp varphi)) by the tangent half-angle substitution."""
    from nearax.geometry import _qi_map
    from nearax.spectral import periodic_grid

    a, nfp = 0.13, 5
    period = 2 * jnp.pi / nfp
    phi = periodic_grid(81, period=period) + 0.48 * period / 81
    angle, slope = _qi_map(phi, jnp.ones_like(phi), period, lambda t: 1 + a * jnp.sin(nfp * t))
    u = nfp * phi / 2
    scale = jnp.sqrt(1 - a**2)
    exact = 2 * jnp.arctan2(jnp.sin(u), scale * jnp.cos(u) - a * jnp.sin(u)) / nfp
    np.testing.assert_allclose(angle, exact, atol=1e-13, rtol=0)
    np.testing.assert_allclose(slope, (1 + a * jnp.sin(nfp * exact)) / scale, atol=1e-13, rtol=0)


def test_qi_axis_has_both_inflections_and_traced_free_modes():
    def build(rc):
        return _qi_axis(rc=rc, zs=[0, 0.01, 0.16], nfp=3, even_mode=4, odd_mode=1)

    rc = jnp.array([1.7, 0.2, -0.03, 0.002, 0.1, -0.0003, 0.0001])
    axis = build(rc)
    samples = evaluate_axis(axis, jnp.array([0.0, jnp.pi / axis.nfp]))
    np.testing.assert_allclose(samples.d2_R_d_phi2, samples.R, atol=1e-13, rtol=0)
    np.testing.assert_allclose(samples.d_R_d_phi, 0, atol=1e-13)
    np.testing.assert_allclose(samples.d2_Z_d_phi2, 0, atol=1e-13)
    np.testing.assert_array_equal(build(axis.rc).rc, axis.rc)

    def observable(x):
        from nearax.geometry import _axis_geometry

        g = _axis_geometry(build(x), 61, qi_field=lambda a: 1 + 0.1 * jnp.cos(3 * a))
        return g.varphi[13] + g.curvature[10] + g.normal_cylindrical[-7, 0]

    gradient = jax.jit(jax.grad(observable))(rc)
    np.testing.assert_array_equal(gradient[jnp.array([1, 4])], 0)
    direction = jnp.array([0.5, 0.0, -0.1, 0.2, 0.0, 0.03, -0.02])
    h = 1e-6
    fd = (observable(rc + h * direction) - observable(rc - h * direction)) / (2 * h)
    np.testing.assert_allclose(gradient @ direction, fd, rtol=1e-7)


@pytest.mark.parametrize("even,odd", [(0, 1), (2, 2), (4, 1), (2, True)])
def test_qi_axis_requires_represented_modes_of_correct_parity(even, odd):
    with pytest.raises(ValueError, match="even and odd"):
        _qi_axis(rc=[1, 0, 0], zs=[0], nfp=1, even_mode=even, odd_mode=odd)


def test_qs_spectral_varphi_accuracy_period_even_nyquist_and_gradient():
    """QS varphi matches nphi=301 at rounding by nphi=31, handles even nphi, and differentiates."""
    from fixtures import CONFIGURATIONS
    from nearax.spectral import fourier_interpolate, periodic_antiderivative, periodic_integral

    for name in ("qa", "qh"):
        cfg = CONFIGURATIONS[name]
        axis = Axis(rc=cfg["rc"], zs=cfg["zs"], nfp=cfg["nfp"])
        period = 2 * jnp.pi / axis.nfp
        ref = compute_axis_geometry(axis, nphi=301)
        ref_offset = ref.varphi - ref.samples.phi
        for nphi in (30, 31):
            g = compute_axis_geometry(axis, nphi=nphi)
            offset = g.varphi - g.samples.phi
            expected = fourier_interpolate(ref_offset, g.samples.phi, period=period)
            np.testing.assert_allclose(offset, expected, atol=2e-14, rtol=0)
            np.testing.assert_allclose(g.varphi[0], 0.0, atol=1e-15)
            np.testing.assert_allclose(
                periodic_integral(g.d_varphi_d_phi, period=period), period, rtol=1e-14
            )
            np.testing.assert_allclose(1 + g.d_d_phi @ offset, g.d_varphi_d_phi, atol=1e-13)

    # Even-nphi Nyquist cosine mode integrates to sin and vanishes at every node.
    for nphi in (24, 30):
        alt = jnp.asarray((-1.0) ** np.arange(nphi), dtype=jnp.float64)
        np.testing.assert_allclose(
            periodic_antiderivative(alt, period=2 * jnp.pi / 3), 0, atol=1e-15
        )

    # Reverse-mode gradient with respect to an axis coefficient matches central differences.
    def observable(rc1):
        axis = Axis(rc=jnp.array([1.0, rc1, 0.01804]), zs=jnp.array([0.0, 0.1581, 0.0182]), nfp=4)
        g = compute_axis_geometry(axis, nphi=31)
        return jnp.sum(jnp.sin(4 * g.varphi) * g.varphi)

    rc1_0, step = 0.17, 1e-6
    grad = float(jax.jit(jax.grad(observable))(rc1_0))
    fd = float((observable(rc1_0 + step) - observable(rc1_0 - step)) / (2 * step))
    np.testing.assert_allclose(grad, fd, rtol=1e-7, atol=1e-9)
