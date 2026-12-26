"""Public solve/Qsc API, input models, lazy diagnostics, and the legacy ``near_axis`` adapter."""

from __future__ import annotations

import subprocess
import sys
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import nearax as nax
from fixtures import CONFIGURATIONS, solve_configuration
from nearax.models import NearAxisInputs
from nearax.near_axis import near_axis

R1_QA = CONFIGURATIONS["r1_qa"]


def standard_field(**kwargs):
    return near_axis(**{**R1_QA, "nphi": 15, **kwargs})


def test_input_models_reject_invalid_values():
    """NearAxisInputs and the adapter reject bad resolution, order, signs and shapes."""

    for overrides, message in (
        ({"nphi": 2}, "nphi"),
        ({"nphi": True}, "nphi"),
        ({"order": 4}, "order"),
        ({"sG": 0}, "sG"),
        ({"spsi": 0}, "spsi"),
        ({"etabar": jnp.ones(2)}, "etabar"),
    ):
        with pytest.raises(ValueError, match=message):
            NearAxisInputs(**{"axis": nax.Axis(rc=[1.0], zs=[0.0]), "etabar": -0.9, **overrides})
    with pytest.raises(ValueError, match="order must be"):
        nax.solve(axis=nax.Axis(rc=[1.0], zs=[0.0]), etabar=-0.9, order="fourth")
    for kwargs, message in (
        ({"nphi": 16}, "odd integer"),
        ({"nphi": True}, "odd integer"),
        ({"rc": [[1.0]], "zs": [[0.0]]}, "one-dimensional"),
        ({"rc": [1.0, 0.1], "zs": [0.0]}, "equal length"),
        ({"order": "r4"}, "order must be"),
    ):
        with pytest.raises(ValueError, match=message):
            standard_field(**kwargs)


def test_higher_order_diagnostics_reject_first_order_solutions():
    """Every r2/r3 diagnostic raises a clear error on an r1 solution."""

    first_order = solve_configuration("r1_qa", nphi=15, order="r1")
    for function in (
        nax.mercier_diagnostics,
        nax.total_field_jet,
        nax.singularity_diagnostics,
        nax.second_order_residuals,
        nax.solve_third_order,
        nax.b20_diagnostics,
        nax.optimal_B2c_value,
    ):
        with pytest.raises(ValueError, match="second-order"):
            function(first_order)
    with pytest.raises(ValueError, match="second-order"):
        nax.plasma_current_source(first_order, formal_radius=0.1)
    for name, message in (
        ("X20", "no 'X20'"),
        ("X3c1", "Lower-order"),
        ("DMerc_times_r2", "Mercier"),
        ("grad_grad_B_axis", "second-derivative"),
        ("r_singularity", "singular"),
    ):
        with pytest.raises(AttributeError, match=message):
            getattr(first_order, name)


def test_diagnostics_are_lazy_unless_requested():
    """Default solves skip diagnostics; requested or attached diagnostics give the same values."""

    kwargs = dict(rc=[1.0, 0.09], zs=[0.0, -0.09], nfp=2, etabar=0.95, order="r2", nphi=31)
    plain = nax.Qsc(**kwargs)
    assert plain.mercier is None and plain.field_jet is None and plain.singularity is None
    assert plain.second_order.linear_report.condition_number is None
    assert plain.root_report.jacobian_condition_number is None

    stored = nax.Qsc(**kwargs, diagnostics=True)
    assert stored.second_order.linear_report.condition_number is not None
    assert stored.root_report.jacobian_condition_number is not None
    np.testing.assert_allclose(plain.r_singularity, stored.r_singularity, rtol=1e-12)
    np.testing.assert_allclose(plain.grad_grad_B_axis, stored.grad_grad_B_axis, atol=1e-10)
    np.testing.assert_allclose(plain.DMerc_times_r2, stored.DMerc_times_r2, rtol=1e-12)
    attached = plain.with_diagnostics()
    np.testing.assert_allclose(attached.singularity.r_singularity, stored.r_singularity)
    assert attached.axis is attached.inputs.axis
    for name in (
        "L_grad_grad_B",
        "grad_grad_B_inverse_scale_length_vs_varphi",
        "r_singularity_vs_varphi",
        "r_singularity_basic_vs_varphi",
    ):
        assert np.all(np.isfinite(getattr(attached, name)))


def test_solve_is_compiled_once_and_lowerable_ahead_of_time():
    """New values or Python/NumPy scalar types do not retrace; the pytree lowers under jit."""

    from nearax.first_order import _solve

    axis = nax.Axis(rc=[1.0, 0.09], zs=[0.0, -0.09], nfp=2)
    nax.solve(axis=axis, etabar=0.95, nphi=23)
    size = _solve._cache_size()
    nax.solve(axis=axis, etabar=jnp.asarray(0.9), nphi=23)
    nax.solve(axis=axis, etabar=1, B0=np.float64(1.1), nphi=23)
    assert _solve._cache_size() == size

    lowered = jax.jit(lambda etabar: nax.solve(axis=axis, etabar=etabar, nphi=23)).lower(0.95)
    assert lowered.compile()(0.95).iota.shape == ()


def test_essos_on_axis_contract():
    """The attributes and methods ESSOS reads from ``near_axis`` exist (ESSOS PR #70)."""

    field = near_axis(**R1_QA, nphi=31)
    attributes = (
        "B0 nfp nphi phi varphi R0 Z0 B_axis grad_B_axis axis_length iota iotaN curvature "
        "torsion elongation L_grad_B x dofs rc zs etabar sigma0 I2 spsi sG"
    ).split()
    methods = (
        "AbsB B_covariant B_contravariant B_mag jacobian get_boundary Frenet_to_cylindrical "
        "phi_of_theta_varphi to_vmec plot Frenet_to_cylindrical_1_point"
    ).split()
    assert field.B_axis.shape == (3, 31)
    assert field.grad_B_axis.shape == (3, 3, 31)
    for harmonic in ("X1c", "X1s", "Y1c", "Y1s"):
        assert getattr(field, harmonic + "_untwisted").shape == (31,)
    assert field.solution.inputs.nphi == 31
    assert field.solution.geometry.position_cartesian.shape == (31, 3)
    children, aux = field._tree_flatten()
    with pytest.raises(ValueError, match="9 leaves"):
        field._tree_unflatten(aux, children[:6])
    assert all(hasattr(field, name) for name in attributes)
    assert all(callable(getattr(field, name)) for name in methods)


def test_legacy_dofs_setters_coerce_and_round_trip():
    """dofs/x setters validate shape, coerce to float64, keep the frame, and survive pytrees."""

    field = standard_field()
    normal_before = jnp.stack([field.normal_R, field.normal_phi, field.normal_z], axis=1)
    field.dofs = field.dofs
    np.testing.assert_array_equal(
        jnp.stack([field.normal_R, field.normal_phi, field.normal_z], axis=1), normal_before
    )
    field.x = field.x.at[-1].set(-0.85)
    np.testing.assert_allclose(field.etabar, -0.85)
    with pytest.raises(ValueError, match="dofs must have shape"):
        field.dofs = jnp.zeros(2)

    integer_inputs = near_axis(rc=[1, 0], zs=[0, 0], etabar=1, B0=1, I2=0, nfp=1, nphi=15)
    assert integer_inputs.rc.dtype == jnp.float64
    integer_inputs.x = [1, 0, 0, 0, 1]
    assert integer_inputs.dofs.dtype == jnp.float64

    leaves, structure = jax.tree_util.tree_flatten(field)
    restored = jax.tree_util.tree_unflatten(structure, leaves)
    np.testing.assert_allclose(restored.iota, field.iota)
    assert restored.order == field.order


def test_legacy_field_methods_are_consistent():
    """|B| = B0 (1 + r etabar cos theta) at first order; covariant/contravariant/jacobian jit."""

    field = standard_field(I2=0.2)
    point = jnp.asarray((0.01, 0.2, 0.1))
    expected = field.B0 * (1 + point[0] * field.etabar * jnp.cos(point[1]))
    np.testing.assert_allclose(field.AbsB(point), expected)
    assert jnp.all(jnp.isfinite(jax.jit(field.B_covariant)(point)))
    assert jnp.all(jnp.isfinite(jax.jit(field.B_contravariant)(point)))
    assert jnp.isfinite(jax.jit(field.jacobian)(point))
    assert jnp.isfinite(field.B_mag(*point))
    second_order = standard_field(order="r2", B2c=0.01, p2=-1.0e3)
    assert jnp.isfinite(second_order.B_mag(*point))


def test_legacy_coordinate_helpers_and_boundary():
    """Frenet-to-cylindrical inversion has zero residual; boundary and Fourier fits have shape."""

    field = standard_field()
    X = 0.01 * field.X1c_untwisted
    Y = 0.01 * field.Y1s_untwisted
    R, Z, phi = field.Frenet_to_cylindrical_1_point(0.0, X, Y)
    assert jnp.all(jnp.isfinite(jnp.asarray((R, Z, phi))))
    residual = field.Frenet_to_cylindrical_residual_func(0.0, phi, X, Y)
    np.testing.assert_allclose(residual, 0.0, atol=2e-14)
    np.testing.assert_allclose(
        field.interpolated_array_at_point(field.R0, 2 * jnp.pi / field.nfp), field.R0[0]
    )

    R_period, Z_period, phi0 = field.Frenet_to_cylindrical(0.01, ntheta=5)
    assert R_period.shape == Z_period.shape == phi0.shape == (5, field.nphi)
    RBC, ZBS = field.to_Fourier(R_period, Z_period, field.nfp, mpol=2, ntor=2)
    assert RBC.shape == ZBS.shape == (5, 3)
    x, y, z, _ = field.get_boundary(r=0.01, ntheta=6, nphi=8, ntheta_fourier=5, mpol=2, ntor=2)
    assert x.shape == (6, 8) and jnp.all(jnp.isfinite(jnp.stack((x, y, z))))
    assert jnp.isfinite(field.phi_of_theta_varphi(0.005, 0.3, 0.1))


def test_legacy_plot_and_vtk_outputs(monkeypatch, tmp_path):
    """plot() creates or reuses 3D axes; to_vtk() writes near-axis and external |B|."""

    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda: None)
    field = standard_field()
    figure, axes = field.plot(r=0.005, ntheta=3, nphi=4, ntheta_fourier=11, show=False, close=True)
    assert axes.figure is figure
    supplied_axes = plt.figure().add_subplot(projection="3d")
    _, returned_axes = field.plot(
        r=0.005,
        ntheta=3,
        nphi=4,
        ntheta_fourier=11,
        ax=supplied_axes,
        show=True,
        close=True,
        axis_equal=False,
    )
    assert returned_axes is supplied_axes

    pytest.importorskip("pyevtk")

    class UniformField:
        def AbsB(self, point):
            return jnp.linalg.norm(point) * 0 + 2.0

    field.to_vtk(tmp_path / "boundary", ntheta=6, nphi=8, ntheta_fourier=11, field=UniformField())
    text = (tmp_path / "boundary.vts").read_bytes()
    assert b"B_NearAxis" in text and b"B_BiotSavart" in text


@pytest.mark.parametrize("case", ["r1_qa", "qh"])
@pytest.mark.parametrize("spsi,sG", [(1, 1), (-1, 1), (1, -1), (-1, -1)])
def test_helical_field_components(case, spsi, sG):
    field = near_axis(**CONFIGURATIONS[case], nphi=31, B0=1.3, I2=0.9, spsi=spsi, sG=sG)
    shift = field.iota - field.iotaN
    if case == "qh":
        assert abs(shift) == pytest.approx(4)
    for r in (0.0, 1e-6, 0.02):
        point = jnp.array([r, 0.4, 0.2])
        np.testing.assert_allclose(
            field.AbsB(point), field.B_mag(r, point[1] + shift * point[2], point[2])
        )
        cov = field.B_covariant(point)
        sup = field.B_contravariant(point)
        np.testing.assert_allclose(cov @ sup, field.AbsB(point) ** 2, rtol=1e-13)
        np.testing.assert_allclose(cov[2] - shift * cov[1], field.G0, rtol=1e-13)
        np.testing.assert_allclose(sup[1] + shift * sup[2], field.iota * sup[2], atol=1e-13)
        np.testing.assert_allclose(field.jacobian(point) * sup[2], spsi * r * field.B0)
        assert jnp.isfinite(jax.grad(lambda x: field.B_contravariant(x)[2])(point)[0])


def test_essos_boozer_boundary_and_field_hessian_layout():
    """The ESSOS adapter returns closed surfaces and keeps the sample axis last."""

    field = standard_field(order="r2", B2c=0.01, p2=-1.0e3)
    x, y, z, radius = field.get_boundary(
        r=0.01,
        ntheta=6,
        nphi=8,
        ntheta_fourier=5,
        mpol=2,
        ntor=2,
        phi_is_varphi=True,
        phi_offset=0.13,
    )
    np.testing.assert_allclose(jnp.hypot(x, y), radius, rtol=1e-13)
    for component in (x, y, z):
        assert component.shape == (6, 8) and np.isfinite(component).all()
        np.testing.assert_allclose(component[:, 0], component[:, -1], atol=1e-12)
        np.testing.assert_allclose(component[0], component[-1], atol=1e-12)
    hessian = field.grad_grad_B_axis
    assert hessian.shape == (3, 3, 3, field.nphi)
    np.testing.assert_array_equal(jnp.moveaxis(hessian, -1, 0), field.solution.grad_grad_B_axis)


def test_boundary_checks_the_number_of_points():
    """2 * modes + 1 points are silent, fewer warn, modes + 1 are refused."""

    field = standard_field()

    def boundary(points, ntor=3):
        return jnp.stack(
            field.get_boundary(r=0.01, ntheta=6, nphi=8, ntheta_fourier=points, mpol=3, ntor=ntor)
        )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        np.testing.assert_allclose(boundary(7), boundary(20), atol=1e-8)
    with pytest.warns(UserWarning, match="mpol=3 with 6 poloidal points.*at least 7"):
        assert jnp.all(jnp.isfinite(boundary(6)))
    with pytest.raises(ValueError, match="mpol=3 needs more than 4 poloidal points, got 4"):
        boundary(4)
    nphi = field.phi.size
    with pytest.warns(UserWarning, match=f"ntor={nphi - 2} with {nphi} toroidal points"):
        boundary(7, ntor=nphi - 2)
    for ntor in (nphi - 1, nphi):
        with pytest.raises(ValueError, match=f"ntor={ntor} needs more than {ntor + 1} toroidal"):
            boundary(7, ntor=ntor)


def test_multiturn_boundary_gradient():
    field = near_axis(rc=[1.0, 0.045], zs=[0.0, -0.045], nfp=3, etabar=-0.9, nphi=15, order="r2")

    def projection(offset):
        x, y, z, _ = field.get_boundary(
            r=0.01,
            ntheta=5,
            nphi=7,
            ntheta_fourier=5,
            mpol=2,
            ntor=2,
            phi_is_varphi=True,
            phi_offset=offset,
        )
        return (0.4 * x - 0.3 * y + 0.2 * z)[1]

    value_grad = jax.jit(jax.value_and_grad(lambda t: projection(t)[0]))
    surface = jax.jit(projection)
    for t in (-2 * np.pi, 3.7 * np.pi):
        base = t - 2 * np.pi * round(t / (2 * np.pi))
        np.testing.assert_allclose(surface(t), surface(base), atol=1e-11, rtol=0)
        _, grad = value_grad(t)
        np.testing.assert_allclose(grad, value_grad(base)[1], atol=1e-10, rtol=0)
        h = 1e-5
        fd = (surface(t + h) - surface(t - h)) / (2 * h)
        assert abs(grad) > 1e-3
        np.testing.assert_allclose(np.asarray(fd)[[0, -1]], grad, atol=1e-8, rtol=1e-6)


def test_classic_positional_solution_and_aliases():
    values = (
        [1.0, 0.045],
        [0.0, -0.045],
        [0.0, 0.01],
        [0.0, 0.02],
        3,
        -0.9,
        0.01,
        1.1,
        0.2,
        -1,
        1,
        15,
        0.02,
        0.03,
        -200.0,
        "r2",
    )
    names = "rc zs rs zc nfp etabar sigma0 B0 I2 sG spsi nphi B2s B2c p2 order".split()
    positional = nax.Qsc(*values)
    keyword = nax.Qsc(**dict(zip(names, values, strict=True)))
    assert isinstance(positional, nax.NearAxisSolution)
    for a, b in zip(jax.tree.leaves(positional), jax.tree.leaves(keyword), strict=True):
        np.testing.assert_array_equal(a, b)
    for name, value in zip(names[:-1], values[:-1], strict=True):
        np.testing.assert_array_equal(getattr(positional, name), value)
    assert positional.nfourier == 2
    assert positional.order == "r2"
    assert positional.lasym
    assert positional.d_d_varphi is positional.geometry.d_d_varphi
    assert positional.R0p is positional.geometry.samples.d_R_d_phi
    assert positional.Z0p is positional.geometry.samples.d_Z_d_phi
    assert positional.d_l_d_varphi is positional.geometry.abs_G0_over_B0
    np.testing.assert_array_equal(positional.inv_L_grad_B, 1 / positional.L_grad_B)


def test_classic_paper_override_stays_traced(monkeypatch):

    monkeypatch.setitem(sys.modules, "qsc", None)

    def transform(eta):
        return nax.Qsc.from_paper("r1 section 5.1", etabar=eta, nphi=15).iota

    derivative = jax.jit(jax.grad(transform))(-0.9)
    for h in (1e-4, 1e-5):
        fd = (transform(-0.9 + h) - transform(-0.9 - h)) / (2 * h)
        np.testing.assert_allclose(derivative, fd, rtol=1e-6)


def test_paper_inputs_and_aliases(monkeypatch):
    from nearax import first_order

    monkeypatch.setattr(first_order, "Qsc", lambda **kwargs: kwargs)
    lookup = nax.Qsc.from_paper
    assert len(first_order._paper_inputs()) == 20
    for i in range(1, 6):
        assert lookup(i) == lookup(f"5.{i}") == lookup(f"r2 section 5.{i}")
    for kind in ("QA", "QH"):
        assert lookup("LandremanPaul2022" + kind) == lookup("precise " + kind)
    assert lookup(1, etabar=0.77)["etabar"] == 0.77
    assert lookup(1)["etabar"] == 0.64
    with pytest.raises(ValueError, match="Unrecognized configuration"):
        lookup("unknown")


def test_native_paper_reference_values():
    # landreman/pyQSC cd75359, Qsc.from_paper(name, nphi=31), iota and B20_mean.
    reference = {
        "r1 section 5.1": (0.4183069094338662, None),
        "r1 section 5.2": (1.9310972553574404, None),
        "r1 section 5.3": (0.31118117968198566, None),
        "r2 section 5.1": (-0.42047335182825857, 0.16212431504754432),
        "r2 section 5.2": (-0.4237239956985318, 0.36549634109263185),
        "r2 section 5.3": (0.9596981597369478, 1.8129933830726364),
        "r2 section 5.4": (-1.1441369511851485, 1.312575397053029),
        "r2 section 5.5": (-0.828885267103851, 26.8775182046793),
        "precise QA": (0.4226317521359173, -0.2220038867659368),
        "precise QA+well": (0.41428401291455363, 0.3295311574048717),
        "precise QH": (-1.2448763207040048, 1.1536862254500677),
        "precise QH+well": (-1.2160591311773006, 1.0900027075697363),
        "2022 QA": (0.41900572366858235, 0.34318429293594865),
        "2022 QH nfp2": (-0.9542365805527082, -0.009726212743776464),
        "2022 QH nfp3 vacuum": (-1.2540217740940043, 0.23160225752592958),
        "2022 QH nfp3 beta": (-1.0876786712563637, 3.937864738506078),
        "2022 QH nfp4 long axis": (-1.7753822382567706, 0.5772378867677469),
        "2022 QH nfp4 well": (-1.1376692609339418, 1.1347436632116865),
        "2022 QH nfp4 Mercier": (-1.6010898144834518, 11.176339146918725),
        "2022 QH nfp7": (-3.647467707380138, 1.5760140248760552),
    }
    for name, (iota, mean) in reference.items():
        actual = nax.Qsc.from_paper(name, nphi=31)
        np.testing.assert_allclose(actual.iota, iota, atol=1e-10, rtol=0, err_msg=name)
        if mean is not None:
            np.testing.assert_allclose(actual.B20_mean, mean, atol=1e-9, rtol=1e-9, err_msg=name)


def test_classic_paper_with_upstream():
    from nearax.first_order import _paper_inputs

    classic = pytest.importorskip("qsc")
    for name, values in _paper_inputs().items():
        assert values == classic.Qsc.from_paper.__func__(lambda **kw: kw, name)
    for name in ("r1 section 5.1", "precise QA", "precise QH"):
        expected = classic.Qsc.from_paper(name, nphi=31)
        actual = nax.Qsc.from_paper(name, nphi=31)
        np.testing.assert_allclose(actual.iota, expected.iota, atol=1e-10, rtol=0)


def test_old_package_name_gives_the_same_modules():
    """pyqsc_jax warns once and gives the nearax modules themselves, not second copies."""

    code = """
import importlib, pkgutil, warnings
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    import pyqsc_jax
    import pyqsc_jax.cli, pyqsc_jax.plotting
    from pyqsc_jax.near_axis import near_axis
import nearax
assert [w.category for w in caught if "nearax" in str(w.message)] == [FutureWarning]
assert pyqsc_jax is nearax and near_axis is nearax.near_axis
for info in pkgutil.iter_modules(nearax.__path__):
    old = importlib.import_module(f"pyqsc_jax.{info.name}")
    assert old is importlib.import_module(f"nearax.{info.name}")
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)
