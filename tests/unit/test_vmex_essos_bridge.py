"""Focused unit tests for the ESSOS zero-re-solve pytree and VMEX bridge."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import nearax as nax
import nearax.vmec as vmec_module
from nearax.near_axis import NearAxisView, near_axis

near_axis_module = importlib.import_module("nearax.near_axis")


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class _FakeVmexParams:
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


class _FakeVmecInput:
    def __init__(self, **kwargs):
        for name, value in kwargs.items():
            setattr(self, name, value)


class _FakeImplicit:
    @staticmethod
    def params_from_input(inp, *, device=None):
        del device
        return _FakeVmexParams(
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
        return jnp.linspace(0.4, 0.5, 5) + 1.0e-4 * jnp.sum(state.rbc)


class _FakeOptimize:
    class QuasisymmetryRatioResidual:
        def __init__(self, surfaces, helicity_m, helicity_n):
            self.surfaces = jnp.asarray(surfaces)
            self.helicity = helicity_m + helicity_n

        def profile_state(self, state, _runtime):
            return self.surfaces**2 + self.helicity + 1.0e-5 * jnp.sum(state.rbc)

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
        __version__="test", VmecInput=_FakeVmecInput, implicit=_FakeImplicit, optimize=_FakeOptimize
    )
    monkeypatch.setattr(vmec_module, "_import_vmex", lambda: module)
    return module


def _qa_solution(*, nphi: int = 11, sG: int = 1, spsi: int = 1, asymmetric: bool = False):
    return nax.Qsc(
        rc=[1.0, 0.045],
        rs=[0.0, 0.005] if asymmetric else [0.0, 0.0],
        zc=[0.0, 0.01] if asymmetric else [0.0, 0.0],
        zs=[0.0, -0.045],
        nfp=3,
        etabar=-0.9,
        nphi=nphi,
        sG=sG,
        spsi=spsi,
        order="r1",
    )


def _qh_solution(*, nphi: int = 11, sG: int = 1, spsi: int = 1):
    return nax.Qsc(
        rc=[1.0, 0.265],
        zs=[0.0, -0.21],
        nfp=3,
        etabar=-2.25,
        nphi=nphi,
        sG=sG,
        spsi=spsi,
        order="r1",
    )


def _make_problem(solution=None, **kwargs):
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
    return nax.to_vmex_problem(solution if solution is not None else _qa_solution(), **options)


def test_near_axis_grad_matches_total_derivative_without_allow_int():
    """jax.grad(lambda f: f.iota)(field) works directly and returns exact total derivatives."""

    rc0 = jnp.asarray([1.0, 0.045])
    zs0 = jnp.asarray([0.0, -0.045])
    etabar0 = jnp.asarray(-0.9)
    field = near_axis(rc=rc0, zs=zs0, nfp=3, etabar=etabar0, nphi=11, order="r1")

    # Direct differentiation through the 9-leaf near_axis pytree (no allow_int=True).
    grad_field = jax.grad(lambda f: f.iota)(field)
    grad_field_jit = jax.jit(jax.grad(lambda f: f.iota))(field)

    expected_d_etabar = jax.grad(
        lambda e: near_axis(rc=rc0, zs=zs0, nfp=3, etabar=e, nphi=11, order="r1").iota
    )(etabar0)
    expected_d_rc = jax.grad(
        lambda rc: near_axis(rc=rc, zs=zs0, nfp=3, etabar=etabar0, nphi=11, order="r1").iota
    )(rc0)
    expected_d_zs = jax.grad(
        lambda zs: near_axis(rc=rc0, zs=zs, nfp=3, etabar=etabar0, nphi=11, order="r1").iota
    )(zs0)

    assert abs(float(expected_d_etabar)) > 1.0e-3
    np.testing.assert_allclose(grad_field.etabar, expected_d_etabar, rtol=1.0e-14, atol=1.0e-14)
    np.testing.assert_allclose(grad_field.rc, expected_d_rc, rtol=1.0e-14, atol=1.0e-14)
    np.testing.assert_allclose(grad_field.zs, expected_d_zs, rtol=1.0e-14, atol=1.0e-14)
    np.testing.assert_allclose(grad_field_jit.etabar, expected_d_etabar, rtol=1.0e-14, atol=1.0e-14)
    np.testing.assert_allclose(grad_field_jit.rc, expected_d_rc, rtol=1.0e-14, atol=1.0e-14)
    np.testing.assert_allclose(grad_field_jit.zs, expected_d_zs, rtol=1.0e-14, atol=1.0e-14)

    # Original 9-leaf structure and invalid child count guard are preserved.
    children, aux = field._tree_flatten()
    assert len(children) == 9
    with pytest.raises(ValueError, match="9 leaves"):
        near_axis._tree_unflatten(aux, children[:6])

    # Closing over an unflattened concrete field inside a trace must not leak tracers onto it.
    unflattened = jax.tree_util.tree_unflatten(
        jax.tree_util.tree_structure(field), jax.tree_util.tree_leaves(field)
    )
    for attr in ("inv_L_grad_B", "R0p", "Z0p", "B_axis", "normal_R"):
        assert getattr(unflattened, attr).shape == getattr(field, attr).shape
    with jax.checking_leaks():
        jax.make_jaxpr(lambda x: x * unflattened.iota)(1.0)
        jax.make_jaxpr(lambda x: x * unflattened.B_axis[0, 0])(1.0)
        np.testing.assert_allclose(
            float(jax.jit(lambda x: unflattened.iota * x)(1.0)), float(field.iota)
        )
        np.testing.assert_allclose(float(unflattened.iota + 1.0), float(field.iota + 1.0))
        np.testing.assert_allclose(float(unflattened.B_axis[0, 0]), float(field.B_axis[0, 0]))


def test_near_axis_precomputed_view_zero_resolve_in_jit_and_matches_field(monkeypatch):
    """field.precomputed() crosses jax.jit with zero solve() calls and matches field outputs."""

    solve_calls = 0
    original_solve = near_axis_module.solve

    def counted_solve(*args, **kwargs):
        nonlocal solve_calls
        solve_calls += 1
        return original_solve(*args, **kwargs)

    monkeypatch.setattr(near_axis_module, "solve", counted_solve)

    field = near_axis(rc=[1.0, 0.045], zs=[0.0, -0.045], nfp=3, etabar=-0.9, nphi=11, order="r2")
    assert solve_calls == 1

    view = field.precomputed()
    assert isinstance(view, NearAxisView)
    assert view.precomputed() is view
    np.testing.assert_allclose(view.dofs, field.dofs, rtol=0.0, atol=0.0)
    assert not hasattr(view, "__nonexistent__")
    assert solve_calls == 1

    point = jnp.asarray((0.01, 0.3, 0.2))

    def eval_field(f, pt):
        r, theta, phi = pt
        return (
            f.iota
            + f.AbsB(pt)
            + f.B_mag(r, theta, phi)
            + jnp.sum(f.B_covariant(pt))
            + jnp.sum(f.B_contravariant(pt))
            + f.jacobian(pt)
            + jnp.sum(f.B_axis)
            + jnp.sum(f.grad_B_axis)
            + jnp.sum(f.normal_R + f.normal_phi + f.normal_z)
            + jnp.sum(f.binormal_R + f.binormal_phi + f.binormal_z)
            + jnp.sum(f.inv_L_grad_B + f.R0p + f.Z0p)
        )

    jit_eval = jax.jit(eval_field)
    expected_val, expected_grad_pt = jax.value_and_grad(lambda pt: eval_field(field, pt))(point)
    assert solve_calls == 1

    # Precomputed view crosses jax.jit and differentiates w.r.t. point without re-solving.
    actual_val, actual_grad_pt = jax.value_and_grad(lambda pt: jit_eval(view, pt))(point)
    assert solve_calls == 1
    np.testing.assert_allclose(actual_val, expected_val, rtol=1.0e-14, atol=1.0e-14)
    np.testing.assert_allclose(actual_grad_pt, expected_grad_pt, rtol=1.0e-14, atol=1.0e-14)

    # Pytree round-trip of the precomputed view calls solve 0 times and matches all attributes.
    leaves, structure = jax.tree_util.tree_flatten(view)
    restored_view = jax.tree_util.tree_unflatten(structure, leaves)
    assert solve_calls == 1
    for attr in (
        "B_axis",
        "grad_B_axis",
        "normal_R",
        "normal_phi",
        "normal_z",
        "binormal_R",
        "binormal_phi",
        "binormal_z",
        "inv_L_grad_B",
        "R0p",
        "Z0p",
        "dofs",
        "x",
        "iota",
        "B20",
    ):
        np.testing.assert_array_equal(getattr(restored_view, attr), getattr(field, attr))

    # Differentiating w.r.t. construction parameters solves once (not again on jit entry).
    def obj_plain(etabar):
        candidate = near_axis(
            rc=[1.0, 0.045], zs=[0.0, -0.045], nfp=3, etabar=etabar, nphi=11, order="r1"
        )
        return eval_field(candidate, point)

    def obj_with_jit_view(etabar):
        candidate = near_axis(
            rc=[1.0, 0.045], zs=[0.0, -0.045], nfp=3, etabar=etabar, nphi=11, order="r1"
        )
        return jit_eval(candidate.precomputed(), point)

    etabar0 = jnp.asarray(-0.9)
    val_plain, grad_plain = jax.value_and_grad(obj_plain)(etabar0)
    calls_before = solve_calls
    val_jit, grad_jit = jax.value_and_grad(obj_with_jit_view)(etabar0)
    assert solve_calls == calls_before + 1
    np.testing.assert_allclose(val_jit, val_plain, rtol=1.0e-14, atol=1.0e-14)
    np.testing.assert_allclose(grad_jit, grad_plain, rtol=1.0e-14, atol=1.0e-14)

    # Mutating dofs on an unflattened near_axis refreshes its solution, and attributes stay mutable.
    field_leaves, field_struct = jax.tree_util.tree_flatten(field)
    restored_field = jax.tree_util.tree_unflatten(field_struct, field_leaves)
    calls_before_mutate = solve_calls
    restored_field.x = restored_field.x.at[-1].set(-0.8)
    assert solve_calls == calls_before_mutate + 1
    np.testing.assert_allclose(restored_field.etabar, -0.8)
    assert not np.allclose(restored_field.iota, field.iota)
    custom_b = jnp.zeros_like(restored_field.B_axis)
    restored_field.B_axis = custom_b
    np.testing.assert_array_equal(restored_field.B_axis, custom_b)


def test_parameters_for_validates_handedness_helicity_lasym_and_nphi(fake_vmex):
    """parameters_for rejects handedness/helicity/lasym mismatches and aliased nphi."""

    qa = _qa_solution(nphi=11)
    problem = _make_problem(qa, ntor=2, ntheta=8, mpol=3)

    # Mismatched handedness (sG * spsi = -1 vs +1).
    flipped_handedness = _qa_solution(nphi=11, sG=-1, spsi=1)
    with pytest.raises(ValueError, match="handedness"):
        problem.parameters_for(flipped_handedness)

    # Matching handedness ((-1)*(-1) == +1) is accepted.
    same_handedness = _qa_solution(nphi=11, sG=-1, spsi=-1)
    assert jnp.all(jnp.isfinite(problem.parameters_for(same_handedness).rbc))

    # Mismatched helicity (QH helicity != QA reference helicity 0).
    qh = _qh_solution(nphi=11)
    assert int(qh.helicity) != 0
    with pytest.raises(ValueError, match="helicity"):
        problem.parameters_for(qh)

    # Under jit another helicity gives NaN.
    assert jnp.all(jnp.isnan(jax.jit(problem.parameters_for)(qh).rbc))

    # The helicity is free if no surface measures it or the user chose helicity_n.
    custom_target = _make_problem(qa, ntor=2, ntheta=8, mpol=3, helicity_n=1)
    assert custom_target.helicity_n == 1
    no_surfaces = _make_problem(qa, ntor=2, ntheta=8, mpol=3, qs_surfaces=())
    for accepting in (custom_target, no_surfaces):
        for solution in (qa, qh):
            assert jnp.all(jnp.isfinite(accepting.parameters_for(solution).rbc))
            assert jnp.all(jnp.isfinite(jax.jit(accepting.parameters_for)(solution).rbc))

    # Nonzero RBS/ZBC rejected when problem.input.lasym is False.
    asymmetric = _qa_solution(nphi=11, asymmetric=True)
    with pytest.raises(ValueError, match="lasym=False"):
        problem.parameters_for(asymmetric)

    # Symmetric inputs with FFT round-off above tolerance still classify as symmetric under the
    # single LASYM rule shared by to_vmex_problem and parameters_for.
    noisy_boundary = vmec_module.dataclasses.replace(
        problem.boundary, RBS=jnp.full_like(problem.boundary.RBS, 1.0e-12)
    )
    assert not vmec_module._is_asymmetric(noisy_boundary, qa, vmec_module._VMEX_ASYMMETRY_TOLERANCE)
    assert not bool(
        vmec_module._boundary_is_asymmetric(
            noisy_boundary, qa, vmec_module._VMEX_ASYMMETRY_TOLERANCE
        )
    )

    # An asymmetric problem (lasym=True) accepts both asymmetric and symmetric solutions.
    asym_problem = _make_problem(asymmetric, ntor=2, qs_surfaces=())
    assert asym_problem.input.lasym
    assert jnp.all(jnp.isfinite(asym_problem.parameters_for(asymmetric).rbs))
    assert jnp.all(jnp.isfinite(asym_problem.parameters_for(qa).rbc))

    # Aliased nphi < 2 * ntor + 1 (here 2*2 + 1 = 5 > 3) is rejected.
    aliased = _qa_solution(nphi=3)
    with pytest.raises(ValueError, match="2 \\* ntor \\+ 1"):
        problem.parameters_for(aliased)

    # Traced symmetric remap stays differentiable; traced asymmetry on lasym=False poisons to NaN.
    def sym_objective(etabar):
        cand = nax.solve(axis=qa.inputs.axis, etabar=etabar, nphi=11, order="r1")
        params = problem.parameters_for(cand)
        return jnp.sum(params.rbc**2)

    val, grad = jax.value_and_grad(sym_objective)(qa.inputs.etabar)
    assert np.isfinite(float(val)) and np.isfinite(float(grad))

    def asym_traced(sigma0):
        cand = nax.solve(
            axis=qa.inputs.axis, etabar=qa.inputs.etabar, sigma0=sigma0, nphi=11, order="r1"
        )
        return problem.parameters_for(cand).rbc

    poisoned = jax.jit(asym_traced)(jnp.asarray(0.2))
    assert np.all(np.isnan(np.asarray(poisoned)))


def test_to_vmex_problem_calls_vmec_boundary_once_and_matches_outputs(fake_vmex, monkeypatch):
    """to_vmex_problem computes vmec_boundary exactly once and preserves parameter outputs."""

    calls = 0
    original_boundary = vmec_module.vmec_boundary

    def counted_boundary(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_boundary(*args, **kwargs)

    monkeypatch.setattr(vmec_module, "vmec_boundary", counted_boundary)

    solution = _qa_solution(nphi=11)
    problem = _make_problem(solution)
    assert calls == 1

    remapped = problem.parameters_for(solution)
    assert calls == 2
    for field_name in ("rbc", "rbs", "zbc", "zbs", "phiedge", "curtor", "pres_scale", "am", "ac"):
        np.testing.assert_allclose(
            getattr(problem.parameters, field_name),
            getattr(remapped, field_name),
            rtol=0.0,
            atol=0.0,
        )
