"""VMEC boundary export and the VMEX problem bridge (with an in-memory VMEX stand-in)."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import nearax as nax
import nearax.vmec as bridge
from fixtures import solve_configuration
from nearax.near_axis import near_axis


def qa_solution(*, nphi: int = 61, asymmetric: bool = False):
    return nax.Qsc(
        rc=[1.0, 0.045],
        rs=[0.0, 0.005] if asymmetric else [0.0, 0.0],
        zc=[0.0, 0.01] if asymmetric else [0.0, 0.0],
        zs=[0.0, -0.045],
        nfp=3,
        etabar=-0.9,
        nphi=nphi,
        order="r2",
    )


def test_surface_matches_independent_per_point_root_solve():
    """The vectorized cylindrical surface equals the adapter's per-point toroidal-angle solve."""

    field = near_axis(rc=[1.0, 0.045], zs=[0.0, -0.045], nfp=3, etabar=-0.9, nphi=31, order="r2")
    old_R, old_Z, old_phi0 = field.Frenet_to_cylindrical(0.01, ntheta=8)
    new_R, new_Z, new_phi0, residual = nax.uniform_cylindrical_surface(
        field.solution, 0.01, ntheta=8
    )

    np.testing.assert_allclose(new_R, old_R, atol=4.0e-13)
    np.testing.assert_allclose(new_Z, old_Z, atol=4.0e-13)
    np.testing.assert_allclose(new_phi0, old_phi0, atol=4.0e-13)
    assert float(residual) < 2.0e-15


def test_vmec_boundary_reconstructs_the_surface():
    """The fitted (mpol, ntor) boundary reproduces R and Z of the near-axis surface to 5e-6."""

    boundary = nax.vmec_boundary(qa_solution(), 0.03, ntheta=40, mpol=12, ntor=14)

    assert float(boundary.maximum_toroidal_angle_residual) < 2.0e-15
    assert bool(boundary.toroidal_angle_converged)
    assert float(boundary.maximum_R_reconstruction_error) < 5.0e-6
    assert float(boundary.maximum_Z_reconstruction_error) < 5.0e-6


def test_to_vmec_is_deterministic_and_writes_mpol_plus_one(tmp_path):
    """Repeated exports are byte-identical; MPOL = mpol + 1 so VMEC keeps the m = mpol mode."""

    solution = qa_solution(nphi=31)
    options = dict(
        r=0.03,
        ntheta=16,
        mpol=4,
        ntor=4,
        parameters={"ns_array": [31], "ftol_array": [1e-10], "niter_array": [3000]},
    )
    export = nax.to_vmec(solution, tmp_path / "input.a", **options)
    nax.to_vmec(solution, tmp_path / "input.b", **options)
    text = export.path.read_text()

    assert (
        sha256(export.path.read_bytes()).digest()
        == sha256((tmp_path / "input.b").read_bytes()).digest()
    )
    assert export.phiedge == np.pi * 0.03**2
    assert not export.lasym
    assert "  MPOL = 5\n" in text
    written = max(
        int(line.split(",")[1].split(")")[0]) for line in text.splitlines() if "RBC(" in line
    )
    assert written == 4
    assert abs(float(export.boundary.RBC[4, 4])) > 1e-14


def test_asymmetric_axis_emits_all_four_coefficient_families(tmp_path):
    """A non-stellarator-symmetric axis sets LASYM and writes RBS and ZBC."""

    export = nax.to_vmec(
        qa_solution(nphi=31, asymmetric=True),
        tmp_path / "input.asym",
        r=0.01,
        ntheta=16,
        mpol=4,
        ntor=4,
    )
    contents = export.path.read_text(encoding="utf-8")

    assert export.lasym
    assert float(np.max(np.abs(export.boundary.RBS))) > 1.0e-4
    assert float(np.max(np.abs(export.boundary.ZBC))) > 1.0e-4
    assert "LASYM = T" in contents and "RBS(" in contents and "ZBC(" in contents


def test_first_and_third_order_exports_and_finite_beta_profiles(tmp_path):
    """r1 and r3 surfaces export; ntor_max caps ntor; I2 and p2 become CURTOR and AM."""

    first_order = solve_configuration("r1_qa", nphi=15, order="r1")
    assert np.all(np.isfinite(nax.vmec_boundary(first_order, 0.005, ntheta=8, mpol=3, ntor=2).R))

    export = nax.to_vmec(
        solve_configuration("qa", nphi=15, order="r3"),
        tmp_path / "input.r3",
        r=0.005,
        ntheta=10,
        mpol=4,
        ntor=4,
        ntor_max=2,
        parameters=nax.VmecInputParameters(
            ns_array=(15,), ftol_array=(1.0e-10,), niter_array=(2000,)
        ),
    )
    assert export.boundary.ntor == 2

    solution = solve_configuration("plasma_dominant_channel", nphi=15)
    export = nax.to_vmec(solution, tmp_path / "input.plasma", r=0.1, ntheta=10, mpol=4, ntor=2)
    contents = export.path.read_text(encoding="utf-8")
    # CURTOR = 2 pi I2 r**2 / mu0 and p(axis) = -p2 r**2 for r = 0.1.
    np.testing.assert_allclose(export.curtor, 210000.0)
    np.testing.assert_allclose(export.pressure_axis, 1000.0)
    assert "AM =" in contents and "CURTOR =" in contents


def test_current_sign_does_not_depend_on_the_poloidal_orientation(tmp_path):
    """Reversing theta flips spsi, I2 and iota: the same field needs the same PHIEDGE and CURTOR."""

    exports, iotas = [], []
    for spsi in (1, -1):
        s = nax.Qsc(
            rc=[1.0, 0.045],
            zs=[0.0, -0.045],
            nfp=3,
            etabar=-0.9,
            nphi=31,
            I2=0.05 * spsi,
            spsi=spsi,
        )
        exports.append(nax.to_vmec(s, tmp_path / "input", r=0.02, ntheta=16, mpol=4, ntor=4))
        iotas.append(s.iota)
    np.testing.assert_allclose(iotas[1], -iotas[0], rtol=1e-12)
    for export in exports:
        np.testing.assert_allclose(export.phiedge, 4e-4 * np.pi, rtol=1e-12)
        np.testing.assert_allclose(export.curtor, 100.0, rtol=1e-12)


def test_legacy_to_vmec_exposes_boundary_coefficients(tmp_path):
    """The adapter's to_vmec writes a file and exposes RBC/RBS/ZBC/ZBS of shape (m, 2n+1)."""

    field = near_axis(rc=[1.0, 0.045], zs=[0.0, -0.045], nfp=3, etabar=-0.9, nphi=31, order="r2")
    export = field.to_vmec(
        tmp_path / "input.legacy", r=0.01, params={"mpol": 4, "ntor": 4}, ntheta=16, ntorMax=4
    )
    assert export.path.exists()
    assert field.RBC.shape == field.RBS.shape == field.ZBC.shape == field.ZBS.shape == (5, 9)


def test_to_vmec_rejects_bad_controls_without_writing(tmp_path):
    """Invalid resolution, tolerances, namelist controls, or an unconverged inversion raise."""

    for kwargs, message in (
        ({"ns_array": (), "ftol_array": (), "niter_array": ()}, "nonempty"),
        ({"ns_array": (15,), "ftol_array": (1.0e-10, 1.0e-11), "niter_array": (2000,)}, "aligned"),
        ({"delt": 0.0}, "positive"),
        ({"nstep": 0}, "positive"),
        ({"tcon0": 0.0}, "positive"),
        ({"ns_array": (2,), "ftol_array": (1.0e-10,), "niter_array": (2000,)}, "at least 3"),
        ({"ns_array": (15,), "ftol_array": (0.0,), "niter_array": (2000,)}, "tolerance"),
        ({"ns_array": (15,), "ftol_array": (1.0e-10,), "niter_array": (0,)}, "iteration"),
    ):
        with pytest.raises(ValueError, match=message):
            nax.VmecInputParameters(**kwargs)

    solution = qa_solution(nphi=15)
    for kwargs, message in (
        ({"r": 0.0}, "r must be positive"),
        ({"r": float("nan")}, "r must be positive"),
        ({"ntor_max": -1}, "ntor_max"),
        ({"coefficient_tolerance": -1.0}, "coefficient_tolerance"),
        ({"coefficient_tolerance": float("nan")}, "coefficient_tolerance"),
        ({"toroidal_angle_tolerance": -1.0}, "toroidal_angle_tolerance"),
        ({"toroidal_angle_tolerance": float("nan")}, "toroidal_angle_tolerance"),
        ({"ntheta": 7, "mpol": 3}, "ntheta"),
        ({"mpol": 0}, "positive"),
        ({"ntor": -1}, "nonnegative"),
        ({"newton_iterations": 0}, "positive"),
        ({"ntheta": 8.0}, "integers"),
        ({"ntor": 8}, "nphi"),
        ({"parameters": {"missing": 1}}, "Unknown VMEC input"),
    ):
        options = {"r": 0.01, "ntheta": 8, "mpol": 3, "ntor": 2, **kwargs}
        with pytest.raises(ValueError, match=message):
            nax.to_vmec(solution, tmp_path / "input.invalid", **options)

    output = tmp_path / "input.unconverged"
    with pytest.raises(RuntimeError, match="no VMEC input was written"):
        nax.to_vmec(qa_solution(), output, r=0.03, ntheta=40, mpol=12, ntor=14, newton_iterations=1)
    assert not output.exists()


# --- VMEX bridge against an in-memory stand-in -------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class FakeParams:
    rbc: jax.Array
    rbs: jax.Array
    zbc: jax.Array
    zbs: jax.Array
    phiedge: jax.Array
    pres_scale: jax.Array
    curtor: jax.Array
    am: jax.Array
    ai: jax.Array
    ac: jax.Array


class FakeVmecInput:
    def __init__(self, **kwargs):
        for name, value in kwargs.items():
            setattr(self, name, value)


class FakeImplicit:
    @staticmethod
    def params_from_input(inp, *, device=None):
        del device
        return FakeParams(
            rbc=jnp.asarray(inp.rbc),
            rbs=jnp.asarray(inp.rbs),
            zbc=jnp.asarray(inp.zbc),
            zbs=jnp.asarray(inp.zbs),
            phiedge=jnp.asarray(inp.phiedge),
            pres_scale=jnp.asarray(inp.pres_scale),
            curtor=jnp.asarray(inp.curtor),
            am=jnp.asarray(inp.am),
            ai=jnp.zeros(21),
            ac=jnp.asarray(inp.ac),
        )

    @staticmethod
    def run(_inp, params, **_kwargs):
        return SimpleNamespace(
            state=params, runtime=SimpleNamespace(), wb=jnp.sum(params.rbc**2), wp=params.am[0]
        )

    @staticmethod
    def iota_profile(state, _runtime):
        return jnp.linspace(0.4, 0.5, 7) + 1.0e-4 * jnp.sum(state.rbc)


class FakeQuasisymmetry:
    def __init__(self, surfaces, helicity_m, helicity_n):
        self.surfaces = jnp.asarray(surfaces)
        self.helicity = helicity_m + helicity_n

    def profile_state(self, state, _runtime):
        return self.surfaces**2 + self.helicity + 1.0e-5 * jnp.sum(state.rbc)


class FakeOptimize:
    QuasisymmetryRatioResidual = FakeQuasisymmetry

    @staticmethod
    def magnetic_well(state, _runtime):
        return 0.1 * state.am[0] + 1.0e-3 * jnp.sum(state.rbc)

    @staticmethod
    def aspect_ratio(state, _runtime):
        return 5.0 + 1.0e-3 * jnp.sum(state.rbc)

    @staticmethod
    def volume(state, _runtime):
        return jnp.abs(state.phiedge) * 10.0


@pytest.fixture
def fake_vmex(monkeypatch):
    module = SimpleNamespace(
        __version__="test", VmecInput=FakeVmecInput, implicit=FakeImplicit, optimize=FakeOptimize
    )
    monkeypatch.setattr(bridge, "_import_vmex", lambda: module)
    return module


def make_problem(solution=None, **kwargs):
    """Build a small problem; an option given as None is left out, so its default applies."""

    options = {
        "r": 0.02,
        "ntheta": 8,
        "mpol": 3,
        "ntor": 2,
        "ns_array": (7,),
        "ftol": 1.0e-7,
        "max_iterations": 200,
        "multigrid": False,
        "qs_surfaces": (0.5, 1.0),
        **kwargs,
    }
    return nax.to_vmex_problem(
        solution if solution is not None else qa_solution(nphi=15),
        **{name: value for name, value in options.items() if value is not None},
    )


def test_vmex_problem_builds_in_memory_and_exposes_quantities(fake_vmex):
    """The problem needs no files; iota sign follows VMEC; QS residual has one entry per surface."""

    problem = make_problem()
    quantities = problem.solve().quantities

    assert problem.vmex_version == "test"
    assert problem.validated_commit == bridge.VMEX_VALIDATED_COMMIT
    assert problem.input.mpol == 4
    assert problem.boundary.RBC.shape == (5, 4)
    assert not problem.finite_beta
    assert quantities.s.shape == quantities.iota.shape == (7,)
    np.testing.assert_allclose(quantities.iota, -quantities.iota_vmec)
    assert quantities.quasisymmetry.shape == (2,)

    # Quasisymmetry is measured by default, except for a quasi-isodynamic solution.
    assert make_problem(qs_surfaces=None).qs_surfaces == (0.25, 0.5, 0.75, 1.0)
    axis, field = dict(rc=[1.0, 0.0, -0.2], zs=[0.0, 0.0, 0.35]), dict(B0_vals=[1.0, 0.1])
    qi = nax.Qic(**axis, **field, d_svals=[0.0, 1.08, 0.26, 0.46], omn_method="buffer", nphi=51)
    assert make_problem(qi, qs_surfaces=None).qs_surfaces == ()

    asymmetric = make_problem(qa_solution(nphi=15, asymmetric=True), qs_surfaces=())
    assert asymmetric.input.lasym
    assert asymmetric.quantities().quasisymmetry.shape == (0,)


@pytest.mark.parametrize("sG", (1, -1))
@pytest.mark.parametrize("spsi", (1, -1))
def test_vmex_signs_follow_the_handedness_of_the_solution(fake_vmex, sG, spsi):
    """All four sign pairs give one surface, traced backwards in theta if sG spsi = -1.

    VMEC's angle is left-handed for all of them. |B| depends on theta - (iota - iotaN) phi, so
    iota and iota - iotaN change sign alike.
    """

    kwargs = dict(rc=[1.0, 0.265], zs=[0.0, -0.21], nfp=4, etabar=-2.25, nphi=31)
    solution = nax.Qsc(**kwargs, sG=sG, spsi=spsi)
    problem = make_problem(solution)
    quantities = problem.quantities()
    np.testing.assert_allclose(quantities.iota, -sG * spsi * quantities.iota_vmec)
    # Reversing theta maps the (m, n) coefficient to (m, -n) and changes the sign of the sines.
    reference, step = make_problem(nax.Qsc(**kwargs)).boundary, sG * spsi
    for actual, expected, sign in (
        (problem.boundary.RBC, reference.RBC, 1),
        (problem.boundary.ZBS, reference.ZBS, step),
    ):
        np.testing.assert_allclose(actual[:, 0], expected[:, 0], atol=1e-12)
        np.testing.assert_allclose(actual[:, 1:], sign * expected[::step, 1:], atol=1e-12)
    assert solution.helicity != 0
    np.testing.assert_allclose(
        4 * problem.helicity_n, -sG * spsi * (solution.iota - solution.iotaN), rtol=1e-12
    )


def test_vmex_parameter_remap_is_traceable(fake_vmex):
    """parameters_for() is differentiable in etabar for a finite-beta configuration."""

    solution = solve_configuration("plasma_stellarator", nphi=15)
    problem = make_problem(solution)
    assert problem.finite_beta
    assert float(problem.quantities().thermal_energy) > 0

    def objective(etabar):
        candidate = nax.solve(
            axis=solution.inputs.axis,
            etabar=etabar,
            B0=solution.inputs.B0,
            B2c=solution.inputs.B2c,
            I2=solution.inputs.I2,
            p2=solution.inputs.p2,
            nphi=15,
            order="r2",
        )
        parameters = problem.parameters_for(candidate, radius=0.018)
        return nax.vmex_radial_quantities(problem, parameters).magnetic_well

    value, derivative = jax.value_and_grad(objective)(solution.inputs.etabar)
    assert np.isfinite(float(value)) and np.isfinite(float(derivative))


def test_vmex_problem_guards(fake_vmex, monkeypatch):
    """Invalid options, QS on asymmetric axes, nfp changes, and missing runtime/API raise."""

    for kwargs, message in (
        ({"r": 0.0}, "positive"),
        ({"qs_surfaces": (0.0,)}, "0 < s"),
        ({"qs_surfaces": (0.75, 0.5)}, "increasing"),
        ({"ns_array": ()}, "nonempty"),
        ({"ns_array": (7, 7)}, "increasing"),
        ({"ftol": 0.0}, "positive"),
        ({"ftol_array": (1.0e-7, 1.0e-8)}, "one positive"),
        ({"max_iterations": 0}, "positive integer"),
        ({"adjoint_tol": 0.0}, "positive and finite"),
        ({"toroidal_angle_tolerance": -1.0}, "nonnegative and finite"),
        ({"newton_iterations": 0}, "positive"),
        ({"ntheta": 7}, "ntheta"),
        ({"helicity_m": 1.5}, "integer"),
        ({"helicity_n": 1.5}, "integer"),
    ):
        with pytest.raises(ValueError, match=message):
            make_problem(**kwargs)
    with pytest.raises(NotImplementedError, match="stellarator-symmetric"):
        make_problem(qa_solution(nphi=15, asymmetric=True))
    with pytest.raises(RuntimeError, match="angle inversion did not converge"):
        make_problem(newton_iterations=1)

    problem = make_problem()
    changed = nax.Qsc(rc=[1.0, 0.02], zs=[0.0, -0.02], nfp=2, etabar=-0.9, nphi=15, order="r2")
    with pytest.raises(ValueError, match="field periods"):
        problem.parameters_for(changed)

    monkeypatch.setattr(
        fake_vmex.implicit,
        "run",
        lambda *_a, **_k: SimpleNamespace(state=problem.parameters, runtime=None, wb=0.0, wp=0.0),
    )
    with pytest.raises(RuntimeError, match="runtime"):
        problem.solve()

    monkeypatch.undo()
    monkeypatch.setattr(
        bridge.importlib,
        "import_module",
        lambda _name: (_ for _ in ()).throw(ImportError("missing")),
    )
    with pytest.raises(ImportError, match="requires VMEX"):
        bridge._import_vmex()
    monkeypatch.setattr(
        bridge.importlib, "import_module", lambda _name: SimpleNamespace(VmecInput=FakeVmecInput)
    )
    with pytest.raises(ImportError, match="implicit, optimize"):
        bridge._import_vmex()


# --- Hoisted sampler, factored reconstruction parity, and boundary AD ---------------------


def _make_solution(kind, *, nphi, asymmetric=False, order="r2", etabar=-0.9, delta=None):
    if kind == "qs":
        rs, zc = ([0.0, 0.005], [0.0, 0.01]) if asymmetric else ([0.0, 0.0], [0.0, 0.0])
        kw = dict(rc=[1.0, 0.045], rs=rs, zc=zc, zs=[0.0, -0.045], nfp=3, etabar=etabar)
        return nax.Qsc(**kw, nphi=nphi, order=order)
    kw = dict(rc=[1.0, 0.0, -0.2], zs=[0.0, 0.0, 0.35], nfp=1, B0_vals=[1.0, 0.1])
    return nax.Qic(
        **kw, d_svals=[0.0, 1.08, 0.26, 0.46], delta=delta, omn_method="buffer", nphi=nphi
    )


def _reference_surface(solution, radius, theta, phi0):
    """Independent per-array reference using jnp.interp (QS) or rfft (QI)."""

    period = 2 * jnp.pi / solution.inputs.axis.nfp
    if solution.qi is None:
        wrapped = jnp.mod(phi0, period)
        ext = jnp.concatenate((solution.phi, jnp.asarray(period)[None]))
        sample = lambda v: jnp.interp(wrapped, ext, jnp.concatenate((v, v[:1])))  # noqa: E731
    else:
        nphi, modes = solution.inputs.nphi, jnp.arange(solution.inputs.nphi // 2 + 1)
        phase = jnp.exp(1j * ((2 * jnp.pi / period) * (phi0 - solution.phi[0]))[..., None] * modes)
        sample = lambda v: jnp.real((phase * jnp.where(modes == 0, 1, 2) / nphi) @ jnp.fft.rfft(v))  # noqa: E731
    X, Y, Z = bridge._displacements(solution, radius, theta, sample)
    g = solution.geometry
    dR, dphi, dZ = (
        X * sample(g.normal_cylindrical[:, k])
        + Y * sample(g.binormal_cylindrical[:, k])
        + Z * sample(g.tangent_cylindrical[:, k])
        for k in range(3)
    )
    aR = sample(solution.R0)
    R, Z_cyl = jnp.hypot(aR + dR, dphi), sample(solution.Z0) + dZ
    return R, Z_cyl, phi0 + jnp.arctan2(dphi, aR + dR), (X, Y, Z)


def _reference_reconstruct(c, s, *, ntheta, nphi, nfp, mpol, ntor):
    phi2d, th2d = jnp.meshgrid(
        jnp.linspace(0, 2 * jnp.pi / nfp, nphi, endpoint=False),
        jnp.linspace(0, 2 * jnp.pi, ntheta, endpoint=False),
        indexing="xy",
    )
    ang = (
        jnp.arange(mpol + 1)[None, :, None, None] * th2d
        - jnp.arange(-ntor, ntor + 1)[:, None, None, None] * nfp * phi2d
    )
    return jnp.sum(
        c[:, :, None, None] * jnp.cos(ang) + s[:, :, None, None] * jnp.sin(ang), axis=(0, 1)
    )


def test_periodic_linear_sample_knots_jvp_and_one_newton_step():
    """O(1) periodic gather matches jnp.interp value and JVP on knots, nextafter, and wraps."""

    nphi, nfp = 51, 3
    period = 2 * np.pi / nfp
    grid = jnp.arange(nphi, dtype=jnp.float64) * (period / nphi)
    y = jnp.cos(nfp * grid) + 0.3 * jnp.sin(2 * nfp * grid)
    ext_g, ext_y = jnp.concatenate((grid, jnp.asarray(period)[None])), jnp.concatenate((y, y[:1]))
    ref = lambda q: jnp.interp(jnp.mod(q, period), ext_g, ext_y)  # noqa: E731
    fast = lambda q: bridge._periodic_linear_sample(q, grid, y[:, None], period)[..., 0]  # noqa: E731

    g_np = np.asarray(grid)
    edges = [-1e-16, 0.0, period, -period, 2 * period, period - 1e-16, period + 1e-16]
    pts = jnp.asarray(
        np.concatenate((g_np, np.nextafter(g_np, -np.inf), np.nextafter(g_np, np.inf), edges))
    )
    ones = jnp.ones_like(pts)
    for fn_r, fn_f in ((ref, fast), (jax.jit(ref), jax.jit(fast))):
        vr, dvr = jax.jvp(fn_r, (pts,), (ones,))
        vf, dvf = jax.jvp(fn_f, (pts,), (ones,))
        np.testing.assert_allclose(vf, vr, atol=1e-14, rtol=1e-14)
        np.testing.assert_allclose(dvf, dvr, atol=1e-12, rtol=1e-12)

    sol, r, ntheta = qa_solution(nphi=nphi, asymmetric=True), jnp.asarray(0.02), 16
    theta = jnp.linspace(0, 2 * jnp.pi, ntheta, endpoint=False)[:, None]
    phi0 = jnp.broadcast_to(sol.phi - sol.phi[0], (ntheta, nphi))
    ref_phi, ref_dphi = jax.jvp(
        lambda p: _reference_surface(sol, r, theta, p)[2], (phi0,), (jnp.ones_like(phi0),)
    )
    _, _, actual_phi0, _ = nax.uniform_cylindrical_surface(
        sol, r, ntheta=ntheta, newton_iterations=1
    )
    np.testing.assert_allclose(actual_phi0, phi0 - (ref_phi - phi0) / ref_dphi, atol=1e-14)


@pytest.mark.parametrize(
    ("kind", "ntheta", "nphi", "asymmetric", "order"),
    (
        ("qs", 16, 24, True, "r1"),
        ("qs", 16, 25, False, "r2"),
        ("qs", 15, 25, True, "r2"),
        ("qs", 15, 25, False, "r3"),
        ("qi", 16, 25, False, "r1"),
        ("qi", 15, 25, False, "r1"),
    ),
)
def test_vmec_boundary_matches_reference_even_and_odd_grids(kind, ntheta, nphi, asymmetric, order):
    """Hoisted sampler and factored reconstruction match reference sums on even/odd grids."""

    mpol, ntor, radius = 5, 5, 0.015
    sol = _make_solution(kind, nphi=nphi, asymmetric=asymmetric, order=order)
    b = nax.vmec_boundary(sol, radius, ntheta=ntheta, mpol=mpol, ntor=ntor)
    assert bool(b.toroidal_angle_converged)
    theta = jnp.linspace(0, 2 * jnp.pi, ntheta, endpoint=False)[:, None]
    ref_R, ref_Z, ref_phi, ref_xyz = _reference_surface(sol, jnp.asarray(radius), theta, b.phi0)
    target_phi = jnp.broadcast_to(sol.phi - sol.phi[0], (ntheta, nphi))
    ref_RBC, ref_RBS = bridge._fft_coefficients(ref_R, mpol, ntor)
    ref_ZBC, ref_ZBS = bridge._fft_coefficients(ref_Z, mpol, ntor)
    kw = dict(ntheta=ntheta, nphi=nphi, nfp=sol.inputs.axis.nfp, mpol=mpol, ntor=ntor)
    rec_R = _reference_reconstruct(ref_RBC, ref_RBS, **kw)
    rec_Z = _reference_reconstruct(ref_ZBC, ref_ZBS, **kw)
    disp = bridge.frenet_displacements(sol, jnp.asarray(radius), theta, b.phi0)
    for a, e in (
        (b.R, ref_R),
        (b.Z, ref_Z),
        (b.RBC, ref_RBC),
        (b.RBS, ref_RBS),
        (b.ZBC, ref_ZBC),
        (b.ZBS, ref_ZBS),
        (b.maximum_toroidal_angle_residual, jnp.max(jnp.abs(ref_phi - target_phi))),
        (b.maximum_R_reconstruction_error, jnp.max(jnp.abs(rec_R - ref_R))),
        (b.maximum_Z_reconstruction_error, jnp.max(jnp.abs(rec_Z - ref_Z))),
        *zip(disp, ref_xyz, strict=True),
    ):
        np.testing.assert_allclose(a, e, atol=1e-13, rtol=1e-13, equal_nan=False)


def test_vmec_boundary_gradients_and_vmap_for_qs_and_qi():
    """vmec_boundary supports jit, vmap, and central-FD-verified gradients for QS and QI."""

    eps, r0, radii = 1e-6, jnp.asarray(0.015), jnp.array([0.012, 0.015, 0.018])
    for kind, key, extra, p0 in (
        ("qs", "etabar", {"asymmetric": True}, jnp.asarray(-0.9)),
        ("qi", "delta", {}, jnp.asarray(0.2 * jnp.pi)),
    ):
        build = lambda r, p, k=kind, param=key, ex=extra: nax.vmec_boundary(  # noqa: E731
            _make_solution(k, nphi=25, **ex, **{param: p}), r, ntheta=16, mpol=5, ntor=5
        )
        loss = lambda r, p, f=build: (  # noqa: E731
            lambda b: (
                jnp.sum(b.RBC**2 + b.ZBS**2)
                + 0.1 * jnp.sum(b.RBS**2 + b.ZBC**2)
                + b.maximum_R_reconstruction_error
                + b.maximum_Z_reconstruction_error
            )
        )(f(r, p))
        val, (dr, dp) = jax.jit(jax.value_and_grad(loss, argnums=(0, 1)))(r0, p0)
        assert np.isfinite(float(val))
        fd_r = (loss(r0 + eps, p0) - loss(r0 - eps, p0)) / (2 * eps)
        fd_p = (loss(r0, p0 + eps) - loss(r0, p0 - eps)) / (2 * eps)
        np.testing.assert_allclose([dr, dp], [fd_r, fd_p], rtol=1e-5, atol=1e-8)
        batched = jax.jit(jax.vmap(lambda r, f=build, p=p0: f(r, p)))(radii)
        single = build(radii[1], p0)
        np.testing.assert_allclose(batched.RBC[1], single.RBC, atol=1e-14)
        np.testing.assert_allclose(batched.ZBS[1], single.ZBS, atol=1e-14)
