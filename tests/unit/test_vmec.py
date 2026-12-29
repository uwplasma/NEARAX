"""VMEC boundary export and the VMEX problem bridge (with an in-memory VMEX stand-in)."""

from __future__ import annotations

import warnings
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


def test_to_vmec_says_which_limit_a_large_radius_exceeds(tmp_path):
    """VMEX 0.18.2 converges for this axis at 0.022 m and has no start at 0.039 m."""

    solution = nax.Qsc(
        rc=[1, 0.57125, -0.034254, -0.013009],
        zs=[0, 0.54127, -0.058379, -0.016018],
        nfp=3,
        etabar=0.9324,
        B2c=-2.5018,
        p2=-96485.0,
        nphi=61,
        order="r2",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        nax.to_vmec(solution, tmp_path / "input.small", r=0.022)
    with pytest.warns(UserWarning, match="VMEC may not start .* No fold was detected at r = 0.02"):
        nax.to_vmec(solution, tmp_path / "input.fold", r=0.039)
    beyond = _make_solution("qs", nphi=31, asymmetric=True)
    with pytest.warns(UserWarning, match="at or above r_singularity = 0.0381"):
        nax.to_vmec(beyond, tmp_path / "input.beyond", r=0.05)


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

    # Symmetric VMEX problems zero ~1e-16 FFT noise in rbs/zbc, matching to_vmec.
    assert not problem.input.lasym
    assert float(np.max(np.abs(problem.input.rbs))) == 0.0
    assert float(np.max(np.abs(problem.input.zbc))) == 0.0
    assert float(jnp.max(jnp.abs(problem.parameters.rbs))) == 0.0
    assert float(jnp.max(jnp.abs(problem.parameters.zbc))) == 0.0

    # QI r3 exports cleanly through to_vmex_problem with exact symmetry and r3 surface shifts.
    qi_kw = dict(
        rc=[1.0, 0.0, -0.2, 0.0],
        zs=[0.0, 0.0, 0.35, 0.0],
        nfp=1,
        B0_vals=[1.2, 0.15],
        d_over_curvature=[0.6, 0.05],
        omn_method="simple-fourier",
        k_buffer=3,
        p2=-1e5,
        I2=0.1,
        X2c_vals=[0.0, 0.05],
        X2s_vals=[0.04, 0.02],
        nphi=51,
    )
    qi_r2_prob = make_problem(
        nax.Qic(**qi_kw, order="r2"), qs_surfaces=None, ntheta=16, mpol=5, ntor=5
    )
    qi_r3_prob = make_problem(
        nax.Qic(**qi_kw, order="r3"), qs_surfaces=None, ntheta=16, mpol=5, ntor=5
    )
    assert qi_r3_prob.qs_surfaces == ()
    assert not qi_r3_prob.input.lasym
    assert qi_r3_prob.finite_beta
    assert float(np.max(np.abs(qi_r3_prob.input.rbs))) == 0.0
    assert float(np.max(np.abs(qi_r3_prob.input.zbc))) == 0.0
    assert float(np.max(np.abs(qi_r3_prob.input.rbc - qi_r2_prob.input.rbc))) > 1e-8

    # Non-zone QI r3: to_vmex_problem warns when dropped asymmetry > 1e-6 * r and updates
    # boundary coefficients and reconstruction errors after symmetric projection.
    qi_nz = nax.Qic(
        rc=[1.0, 0.0, -0.2, 0.0],
        zs=[0.0, 0.0, 0.35, 0.0],
        nfp=1,
        B0_vals=[1.0, 0.15],
        d_over_curvature=[0.65, 0.05],
        omn_method="non-zone",
        k_buffer=1,
        X2c_vals=[0.0, 0.1],
        X2s_vals=[0.1, 0.05],
        order="r3",
        nphi=51,
    )
    with pytest.warns(UserWarning, match="increase nphi"):
        nz_prob = make_problem(qi_nz, r=0.05, qs_surfaces=None, ntheta=24, mpol=6, ntor=10)
    assert not nz_prob.input.lasym
    np.testing.assert_array_equal(np.asarray(nz_prob.boundary.RBC), nz_prob.input.rbc)
    np.testing.assert_array_equal(np.asarray(nz_prob.boundary.RBS), nz_prob.input.rbs)
    np.testing.assert_array_equal(np.asarray(nz_prob.boundary.ZBC), nz_prob.input.zbc)
    np.testing.assert_array_equal(np.asarray(nz_prob.boundary.ZBS), nz_prob.input.zbs)
    grid_kw = dict(ntheta=24, nphi=51, nfp=1, mpol=6, ntor=10)
    expected_r_err = float(
        jnp.max(
            jnp.abs(
                nz_prob.boundary.R
                - bridge._reconstruct_surface(
                    jnp.asarray(nz_prob.input.rbc), jnp.asarray(nz_prob.input.rbs), **grid_kw
                )
            )
        )
    )
    expected_z_err = float(
        jnp.max(
            jnp.abs(
                nz_prob.boundary.Z
                - bridge._reconstruct_surface(
                    jnp.asarray(nz_prob.input.zbc), jnp.asarray(nz_prob.input.zbs), **grid_kw
                )
            )
        )
    )
    np.testing.assert_allclose(
        float(nz_prob.boundary.maximum_R_reconstruction_error), expected_r_err, atol=1e-14
    )
    np.testing.assert_allclose(
        float(nz_prob.boundary.maximum_Z_reconstruction_error), expected_z_err, atol=1e-14
    )

    # Well-resolved smooth QI (dropped asymmetry << 1e-6 * r) emits no dropped-asymmetry warning,
    # and coarse smooth QI (nphi=31) stays finite under jax.jit(parameters_for).
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        make_problem(
            nax.Qic(**(qi_kw | {"nphi": 81}), order="r3"),
            r=0.02,
            qs_surfaces=None,
            ntheta=16,
            mpol=5,
            ntor=5,
        )
    qi_smooth_31 = nax.Qic(**(qi_kw | {"nphi": 31}), order="r3")
    p31 = make_problem(qi_smooth_31, r=0.05, qs_surfaces=None, ntheta=16, mpol=5, ntor=5)
    traced_params = jax.jit(p31.parameters_for)(qi_smooth_31)
    assert bool(jnp.all(jnp.isfinite(traced_params.rbc)))
    assert bool(jnp.all(jnp.isfinite(traced_params.zbs)))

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
    """Per-array surface assembly checking stacked/deferred-Z assembly and projection.

    Uses the periodic cubic spline in Hermite form for QS (checked independently against
    ``scipy.interpolate.CubicSpline`` below) and ``rfft`` for QI.
    """

    nphi, period = solution.inputs.nphi, 2 * jnp.pi / solution.inputs.axis.nfp
    phi_origin = solution.phi[0]
    if solution.qi is None:

        def sample(v):
            slope = bridge._periodic_cubic_slopes(v[:, None])[:, 0]
            u = jnp.mod((phi0 - phi_origin) * (nphi / period), nphi)
            i = jnp.clip(jnp.floor(u).astype(jnp.int32), 0, nphi - 1)
            j, t = (i + 1) % nphi, u - i
            y0, y1, d0, d1 = v[i], v[j], slope[i], slope[j]
            return y0 + t * (
                d0 + t * (3.0 * (y1 - y0) - 2.0 * d0 - d1 + t * (2.0 * (y0 - y1) + d0 + d1))
            )
    else:
        modes = jnp.arange(nphi // 2 + 1)
        phase = jnp.exp(1j * ((2 * jnp.pi / period) * (phi0 - phi_origin))[..., None] * modes)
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


@pytest.mark.parametrize("nphi", (24, 25))
def test_periodic_cubic_spline_matches_scipy_value_jvp_grad_and_f32(nphi):
    """Periodic cubic Hermite sampler matches scipy CubicSpline, FD profile grads, and float32."""

    from scipy.interpolate import CubicSpline

    nfp, period = 5, 2 * np.pi / 5
    phi_origin = 0.173
    grid = phi_origin + np.arange(nphi, dtype=np.float64) * (period / nphi)
    rng = np.random.default_rng(100 + nphi)
    profile = rng.standard_normal(nphi)
    fake_sol = SimpleNamespace(
        inputs=SimpleNamespace(nphi=nphi, axis=SimpleNamespace(nfp=nfp)),
        phi=jnp.asarray(grid),
        qi=None,
    )

    cs = CubicSpline(
        np.append(grid, phi_origin + period), np.append(profile, profile[0]), bc_type="periodic"
    )
    edges = [
        phi_origin - 1e-16,
        phi_origin,
        phi_origin + period - 1e-16,
        phi_origin + period,
        phi_origin + period + 1e-16,
        -0.41,
        2.3 * period + phi_origin,
    ]
    interior = phi_origin + rng.uniform(0.0, period, size=40)
    pts = np.concatenate(
        (grid, np.nextafter(grid, -np.inf), np.nextafter(grid, np.inf), edges, interior)
    )
    pts_j = jnp.asarray(pts)
    ones = jnp.ones_like(pts_j)

    def eval_fn(q, y):
        return bridge._table_sampler(fake_sol, {"f": y})(q)("f")

    for fn in (
        lambda q: eval_fn(q, jnp.asarray(profile)),
        jax.jit(lambda q: eval_fn(q, jnp.asarray(profile))),
    ):
        val, dval = jax.jvp(fn, (pts_j,), (ones,))
        np.testing.assert_allclose(val, cs(pts), atol=1e-13, rtol=1e-13)
        np.testing.assert_allclose(dval, cs(pts, 1), atol=1e-12, rtol=1e-12)

    # C2 second derivative matches scipy away from knots and is continuous across knots.
    d2 = jax.vmap(jax.grad(jax.grad(lambda q: eval_fn(q, jnp.asarray(profile)))))(
        jnp.asarray(interior)
    )
    np.testing.assert_allclose(d2, cs(interior, 2), atol=1e-10, rtol=1e-10)

    # Even-nphi Nyquist alternating mode has identically zero nodal slopes.
    if nphi % 2 == 0:
        nyquist = jnp.asarray((-1.0) ** np.arange(nphi), dtype=jnp.float64)
        np.testing.assert_allclose(bridge._periodic_cubic_slopes(nyquist[:, None]), 0.0, atol=1e-15)

    # Reverse-mode gradient with respect to profile entries matches central finite differences.
    weights = jnp.asarray(rng.standard_normal(interior.size))
    loss = lambda y: jnp.sum(weights * eval_fn(jnp.asarray(interior), y))  # noqa: E731
    grad_y = jax.jit(jax.grad(loss))(jnp.asarray(profile))
    eps = 1e-6
    fd_y = np.array(
        [
            float(
                loss(jnp.asarray(profile).at[k].add(eps))
                - loss(jnp.asarray(profile).at[k].add(-eps))
            )
            / (2 * eps)
            for k in range(nphi)
        ]
    )
    np.testing.assert_allclose(grad_y, fd_y, atol=1e-8, rtol=1e-7)

    # Explicit float32 preservation in value and JVP.
    fake_f32 = SimpleNamespace(
        inputs=fake_sol.inputs, phi=jnp.asarray(grid, dtype=jnp.float32), qi=None
    )
    p32 = jnp.asarray(profile, dtype=jnp.float32)
    q32 = jnp.asarray(interior, dtype=jnp.float32)
    v32, dv32 = jax.jit(
        lambda q: jax.jvp(
            lambda x: bridge._table_sampler(fake_f32, {"f": p32})(x)("f"), (q,), (jnp.ones_like(q),)
        )
    )(q32)
    assert v32.dtype == jnp.float32 and dv32.dtype == jnp.float32
    np.testing.assert_allclose(v32, cs(interior), atol=2e-5, rtol=2e-5)


def test_uniform_cylindrical_surface_one_newton_step_matches_reference():
    """One Newton update of uniform_cylindrical_surface matches per-array spline JVP."""

    sol, r, ntheta = qa_solution(nphi=51, asymmetric=True), jnp.asarray(0.02), 16
    theta = jnp.linspace(0, 2 * jnp.pi, ntheta, endpoint=False)[:, None]
    phi0 = jnp.broadcast_to(sol.phi - sol.phi[0], (ntheta, 51))
    ref_phi, ref_dphi = jax.jvp(
        lambda p: _reference_surface(sol, r, theta, p)[2], (phi0,), (jnp.ones_like(phi0),)
    )
    _, _, actual_phi0, _ = nax.uniform_cylindrical_surface(
        sol, r, ntheta=ntheta, newton_iterations=1
    )
    np.testing.assert_allclose(actual_phi0, phi0 - (ref_phi - phi0) / ref_dphi, atol=1e-14)


def test_periodic_cubic_spline_convergence_for_qa_and_qh():
    """QA converges at ~4th order (4.5e-8 m at nphi=61); QH improves ~26x over linear."""

    ntheta, mpol, ntor = 40, 12, 14

    def max_err(b, ref):
        return float(max(jnp.max(jnp.abs(b.RBC - ref.RBC)), jnp.max(jnp.abs(b.ZBS - ref.ZBS))))

    qa_ref = nax.vmec_boundary(
        solve_configuration("qa", nphi=181, order="r2"), 0.05, ntheta=ntheta, mpol=mpol, ntor=ntor
    )
    qa31 = nax.vmec_boundary(
        solve_configuration("qa", nphi=31, order="r2"), 0.05, ntheta=ntheta, mpol=mpol, ntor=ntor
    )
    qa61 = nax.vmec_boundary(
        solve_configuration("qa", nphi=61, order="r2"), 0.05, ntheta=ntheta, mpol=mpol, ntor=ntor
    )
    qa101 = nax.vmec_boundary(
        solve_configuration("qa", nphi=101, order="r2"), 0.05, ntheta=ntheta, mpol=mpol, ntor=ntor
    )
    e_qa31, e_qa61, e_qa101 = max_err(qa31, qa_ref), max_err(qa61, qa_ref), max_err(qa101, qa_ref)
    assert e_qa61 < 1.0e-7 and e_qa101 < 1.0e-8
    assert np.log(e_qa31 / e_qa61) / np.log(61 / 31) > 3.3
    assert np.log(e_qa61 / e_qa101) / np.log(101 / 61) > 3.5

    # QH (nonzero helicity): converges at ~4th order with spectral varphi (~4.8e-8 m at nphi=61).
    qh_ref = nax.vmec_boundary(
        solve_configuration("qh", nphi=181, order="r2"), 0.05, ntheta=ntheta, mpol=mpol, ntor=ntor
    )
    qh31 = nax.vmec_boundary(
        solve_configuration("qh", nphi=31, order="r2"), 0.05, ntheta=ntheta, mpol=mpol, ntor=ntor
    )
    qh61 = nax.vmec_boundary(
        solve_configuration("qh", nphi=61, order="r2"), 0.05, ntheta=ntheta, mpol=mpol, ntor=ntor
    )
    e_qh31, e_qh61 = max_err(qh31, qh_ref), max_err(qh61, qh_ref)
    assert e_qh61 < 1.0e-7 and np.log(e_qh31 / e_qh61) / np.log(61 / 31) > 3.5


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


@pytest.mark.parametrize("kind, tolerance", [("qi", 1e-14), ("qs", 1e-3)])
def test_export_error_includes_symmetry_and_tolerance(tmp_path, kind, tolerance):
    """Reconstruct the text independently, including discarded QI parity components."""
    import re

    s = _make_solution(kind, nphi=31, asymmetric=kind == "qs")
    export = nax.to_vmec(s, tmp_path / "input", r=0.05, coefficient_tolerance=tolerance)
    assert export.lasym == (kind == "qs")
    text = export.path.read_text()
    b = export.boundary
    t, p = 2 * np.pi * np.arange(40)[:, None] / 40, 2 * np.pi * np.arange(31) / 31
    for name, grid in [("R", b.R), ("Z", b.Z)]:
        fit = np.zeros_like(grid)
        for family, func in [("C", np.cos), ("S", np.sin)]:
            key = name + "B" + family
            coeff = np.zeros_like(b.RBC)
            for i, j, value in re.findall(key + r"\((-?\d+),(\d+)\) = (\S+?)(?:,|\s)", text):
                n, m = int(i), int(j)
                fit += float(value) * func(m * t - n * p)
                coeff[n + b.ntor, m] = float(value)
            np.testing.assert_array_equal(coeff, getattr(b, key))
        error = np.max(abs(np.asarray(grid) - fit))
        np.testing.assert_allclose(
            getattr(b, "maximum_" + name + "_reconstruction_error"), error, atol=1e-13
        )
        assert f"max_{name}_error = {error:.6e}" in text
