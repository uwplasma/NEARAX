"""Command-line and TOML driver for all NEARAX features."""

from __future__ import annotations

import argparse
import inspect
import json
import math
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import numpy as np

import nearax as nax
from nearax import Qic, Qsc
from nearax.first_order import _paper_inputs
from nearax.models import QI_LABELS

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

_USAGE = "Usage: nearax case.toml [options]"
_Rule = tuple[Callable[[Any], bool], str]


def _fs(words: str) -> frozenset[str]:
    return frozenset(words.split())


def _sig(fn: Any, drop: str = "") -> frozenset[str]:
    return frozenset(inspect.signature(fn).parameters) - _fs(drop)


def _num(v: Any) -> bool:
    return type(v) in (int, float) and math.isfinite(v)


def _int(v: Any) -> bool:
    return type(v) is int


def _ge(fn: Callable[[Any], bool], lo: int | float) -> Callable[[Any], bool]:
    return lambda v: fn(v) and v >= lo


def _one_of(*xs: Any) -> Callable[[Any], bool]:
    return lambda v: type(v) in {type(x) for x in xs} and v in xs


def _seq(fn: Callable[[Any], bool], lo: int = 0, exact: int | None = None) -> Callable[[Any], bool]:
    return lambda v: (
        isinstance(v, list) and len(v) >= lo and exact in (None, len(v)) and all(fn(x) for x in v)
    )


_VMEC_P, _VMEC_K = _sig(nax.VmecInputParameters), _sig(nax.to_vmec, "solution filename parameters")
_VMEX_K, _OPT_K = _sig(nax.to_vmex_problem, "solution device"), _sig(nax.optimize_B2c, "solution")
_PLASMA_K, _QSC_ONLY = _sig(nax.plasma_field_on_axis, "solution"), _fs("preset etabar B0 B2c B2s")
_QIC_ONLY = _sig(Qic, "rc zs nfp sigma0 I2 p2 order sG spsi nphi diagnostics root_options")
_EQ_SECS = _fs("equilibrium axis qi second_order")
_SECTIONS: dict[str, frozenset[str]] = {
    "equilibrium": _fs("kind preset etabar B0 nphi sG spsi order diagnostics sigma0 I2 p2"),
    "axis": _fs("rc rs zc zs nfp"),
    "qi": _QIC_ONLY,
    "second_order": _fs("B2c B2s p2 I2 X2c_vals X2s_vals X2c_spline X2s_spline qi_X2_knots"),
    "solver": _sig(nax.RootSolveOptions),
    "optimize": _fs("enabled") | _OPT_K,
    "diagnostics": _fs("b20 smooth_maximum_power mercier singularity residuals qi_r2")
    | _fs("angular_resolution newton_iterations"),
    "field_jet": _fs("enabled"),
    "plasma": _fs("enabled") | _PLASMA_K,
    "vmec": _fs("enabled path order") | _VMEC_K | _VMEC_P,
    "vmex": _fs("enabled order") | _VMEX_K,
    "output": _fs("json npz pretty"),
}
_FLAT_KEYS = _SECTIONS["equilibrium"] | _SECTIONS["axis"] | _QIC_ONLY | _QSC_ONLY

_POS_INT: _Rule = (_ge(_int, 1), "a positive integer")
_EXP_ORDER: _Rule = (_one_of("auto", "solution", "r1", "r2", "r3"), "export order")
_NN: _Rule = (_ge(_num, 0), "a nonnegative finite number")
_N0: _Rule = (_ge(_int, 0), "a nonnegative integer")
_FA, _NUMS1 = (_seq(_num), "an array of finite numbers"), _seq(_num, 1)
_BL: _Rule = (lambda v: type(v) is bool, "a boolean")
_POS_NUM: _Rule = (lambda v: _num(v) and v > 0, "a positive finite number")
_RULES: dict[str, _Rule] = {
    k: (fn, desc)
    for names, fn, desc in (
        ("etabar sigma0 B0 I2 B2s B2c p2 k_second_order_SS delta", _num, "a finite number"),
        ("r delt tcon0 ftol adjoint_tol formal_radius", *_POS_NUM),
        ("atol rtol step_tolerance degeneracy_tolerance", *_NN),
        ("toroidal_angle_tolerance coefficient_tolerance", *_NN),
        ("nfp nphi sG spsi k_buffer p_buffer helicity_m helicity_n", _int, "an integer"),
        ("ntheta mpol nstep max_iterations qi_X2_knots", *_POS_INT),
        ("ntor ntor_max max_steps max_backtracking_steps newton_iterations", *_N0),
        ("diagnostics enabled exact_condition_number b20 mercier", *_BL),
        ("singularity residuals qi_r2 multigrid pretty", *_BL),
        ("preset path json npz", lambda v: type(v) is str and bool(v), "a nonempty string"),
        ("rc rs zc zs qs_surfaces", *_FA),
        (
            "B0_vals d_svals label_svals X2c_vals ftol_array X2c_spline",
            _NUMS1,
            "a nonempty array of finite numbers",
        ),
        ("ns_array niter_array", _seq(_int, 1), "an array of at least 1 integers"),
        (
            "B0_spline d_over_curvature_spline X2s_spline",
            _seq(_num, 2),
            "an array of at least 2 finite numbers",
        ),
        ("d_over_curvature X2s_vals", lambda v: _num(v) or _NUMS1(v), "a number or nonempty array"),
        ("inflection_modes", _seq(_int, 2, 2), "an array of two integers"),
        ("kind", _one_of("qsc", "qic"), "'qsc' or 'qic'"),
        ("order", _one_of(1, 2, 3, "r1", "r2", "r3"), "1, 2, 3, 'r1', 'r2' or 'r3'"),
        ("omn_method", _one_of(*QI_LABELS), ", ".join(sorted(QI_LABELS))),
        ("smooth_maximum_power", _ge(_int, 2), "an integer >= 2"),
        ("angular_resolution", _ge(_int, 8), "an integer >= 8"),
    )
    for k in names.split()
}
_F = {
    "b20": "weighted_mean weighted_l2 smooth_maximum grid_maximum"
    " peak_to_peak nonzero_fourier_norm fourier_tail_ratio",
    "mercier": "d2_volume_d_psi2 DGeod_times_r2 DWell_times_r2 DMerc_times_r2",
    "jet": "grad_grad_B_inverse_scale_length maximum_field_error maximum_gradient_error"
    " maximum_divergence maximum_derivative_asymmetry maximum_divergence_gradient",
    "vmec_b": "max_phi_residual=maximum_toroidal_angle_residual"
    " max_R_error=maximum_R_reconstruction_error max_Z_error=maximum_Z_reconstruction_error",
    "base": "phi varphi R0 Z0 curvature torsion sigma iota iotaN G0"
    " X1c X1s Y1c Y1s elongation L_grad_B B_axis grad_B_axis",
    "r2": "X20 X2c X2s Y20 Y2c Y2s Z20 Z2c Z2s B20 B2c B2s beta_0 beta_1c beta_1s G2",
}


def list_presets() -> list[str]:
    """Return sorted names of all bundled paper presets."""
    return sorted(_paper_inputs())


def _is_on(cfg: dict[str, Any], sec: str) -> bool:
    return sec in cfg["present"] and cfg[sec].get("enabled", True)


def _sub(m: dict[str, Any], ks: str | frozenset[str]) -> dict[str, Any]:
    return {k: m[k] for k in (ks.split() if isinstance(ks, str) else ks) if k in m}


def _pick(obj: Any, words: str) -> dict[str, float]:
    return {(p := w.split("="))[0]: float(getattr(obj, p[-1])) for w in words.split()}


def _check(key: str, value: Any, sec: str | None = None) -> None:
    ok, desc = (
        (_EXP_ORDER if key == "order" else _POS_INT)
        if sec in ("vmec", "vmex") and key in ("order", "newton_iterations")
        else _RULES[key]
    )
    if not ok(value):
        raise ValueError(f"{key} must be {desc}")


def _save(arr: dict[str, np.ndarray], want: bool, obj: Any, names: str, pre: str = "") -> None:
    if want and obj is not None:
        arr.update({f"{pre}{k}": np.asarray(getattr(obj, k)) for k in names.split()})


def _set_key(cfg: dict[str, Any], sec: str | None, key: str, val: Any, dup: bool = False) -> None:
    _check(key, val, sec)
    target = cfg["eq"] if sec is None or sec in _EQ_SECS else cfg[sec]
    if dup and key in target:
        raise ValueError(f"Duplicate TOML key {key!r} across sections")
    if sec is not None:
        cfg["present"].add(sec)
    target[key] = val


def parse_toml_config(raw: dict[str, Any]) -> dict[str, Any]:
    """Validate flat and sectioned TOML inputs into a normalized config dict."""
    cfg: dict[str, Any] = {"eq": {}, "present": set()}
    for sec in _SECTIONS.keys() - _EQ_SECS:
        cfg[sec] = {}
    for key, value in raw.items():
        if key in _SECTIONS and not (key == "diagnostics" and not isinstance(value, dict)):
            if not isinstance(value, dict):
                raise ValueError(f"[{key}] must be a TOML table")
            if unknown := sorted(set(value) - _SECTIONS[key]):
                raise ValueError(f"Unsupported TOML key '{key}.{unknown[0]}'")
            cfg["present"].add(key)
            for subkey, subval in value.items():
                _set_key(cfg, key, subkey, subval, dup=True)
        elif key in _FLAT_KEYS:
            _set_key(cfg, None, key, value, dup=True)
        else:
            raise ValueError(f"Unsupported TOML key {key!r}. See the Python Qsc/Qic API.")
    return cfg


class _UsageFormatter(argparse.HelpFormatter):
    def _format_usage(self, usage, actions, groups, prefix):
        return super()._format_usage(usage, actions, groups, prefix or "Usage: ")


def _apply_cli(cfg: dict[str, Any], args: argparse.Namespace) -> None:
    for spec in args.set:
        if "=" not in spec:
            raise ValueError(f"--set expects [section.]key=value, got {spec!r}")
        lhs, raw = (s.strip() for s in spec.split("=", 1))
        try:
            val: Any = tomllib.loads(f"v = {raw}")["v"]
        except tomllib.TOMLDecodeError:
            val = raw
        sec, key = lhs.split(".", 1) if "." in lhs else (None, lhs)
        if not (key in _SECTIONS.get(sec, ()) if sec is not None else key in _FLAT_KEYS):
            raise ValueError(f"Unsupported key {lhs!r} in --set")
        _set_key(cfg, sec, key, val)
    order_v = int(args.order) if args.order in ("1", "2", "3") else args.order
    for v, sec, key in (
        (args.preset, None, "preset"),
        (order_v, None, "order"),
        (args.to_vmec, "vmec", "path"),
        (True if args.to_vmec is not None else None, "vmec", "enabled"),
        (True if args.vmex else None, "vmex", "enabled"),
        (args.json_path, "output", "json"),
        (args.npz_path, "output", "npz"),
        (True if args.pretty else None, "output", "pretty"),
    ):
        if v is not None:
            _set_key(cfg, sec, key, v)
    if args.r is not None:
        _check("r", args.r, "vmec")
        targets = [s for s in ("vmec", "vmex") if _is_on(cfg, s)]
        if not targets:
            raise ValueError("--r requires --to-vmec, --vmex, [vmec], or [vmex]")
        for s in targets:
            cfg[s]["r"] = args.r


def _preflight(cfg: dict[str, Any], source: Path | None) -> tuple[Path | None, Path | None]:
    for a, b in (("B0_vals", "B0_spline"), ("X2c_vals", "X2c_spline"), ("X2s_vals", "X2s_spline")):
        if a in cfg["eq"] and b in cfg["eq"]:
            raise ValueError(f"Specify either {a} or {b}, not both")
    for sec, req in (("vmec", "path"), ("plasma", "formal_radius")):
        if _is_on(cfg, sec) and req not in cfg[sec]:
            raise ValueError(f"{sec}.{req} is required when [{sec}] is enabled")
    diag = cfg["diagnostics"]
    for parent, key in (
        ("b20", "smooth_maximum_power"),
        ("singularity", "angular_resolution"),
        ("singularity", "newton_iterations"),
    ):
        if key in diag and not diag.get(parent):
            raise ValueError(f"diagnostics.{key} requires diagnostics.{parent} = true")
    vmec_on, vmex_on = _is_on(cfg, "vmec"), _is_on(cfg, "vmex")
    if vmec_on and vmex_on:
        for key in ("order", "r"):
            v1, v2 = cfg["vmec"].get(key), cfg["vmex"].get(key)
            if v1 is not None and v2 is not None and v1 != v2:
                raise ValueError(f"vmec.{key} and vmex.{key} must match when both are enabled")
        if cfg["vmec"].get("r") is None and cfg["vmex"].get("r") is None:
            raise ValueError("r must be set when both [vmec] and [vmex] are enabled")
    json_p = Path(j) if (j := cfg["output"].get("json")) else None
    npz_p = (
        Path(n if n.endswith(".npz") else f"{n}.npz") if (n := cfg["output"].get("npz")) else None
    )
    seen: dict[Any, str] = {}
    for label, p in (
        ("input TOML", source),
        ("vmec.path", Path(cfg["vmec"]["path"]) if vmec_on else None),
        ("output.json", json_p),
        ("output.npz", npz_p),
    ):
        if p is None:
            continue
        res = p.resolve()
        st = p.stat() if p.exists() else None
        idents: list[Any] = [res, str(res).casefold()]
        if st is not None:
            idents.append((st.st_dev, st.st_ino))
        for ident in idents:
            if ident in seen:
                raise ValueError(f"Output path collision between {seen[ident]} and {label}: {p}")
            seen[ident] = label
    return json_p, npz_p


def _export_sol(sol: Any, cfg: dict[str, Any], vmec_on: bool, vmex_on: bool) -> tuple[Any, str]:
    o = (vmec_on and cfg["vmec"].get("order")) or (vmex_on and cfg["vmex"].get("order")) or "auto"
    r2, r3 = sol.second_order is not None, getattr(sol, "third_order", None) is not None
    if o in ("r2", "r3") and not r2:
        raise ValueError(f"export order={o!r} requires a second-order solution")
    out = sol
    if o in ("auto", "r3") and r2 and not r3:
        out = nax.solve_third_order(sol)
    elif o == "r2" and r3:
        out = replace(sol, inputs=replace(sol.inputs, order=2), third_order=None)
    elif o == "r1" and r2:
        out = replace(sol, inputs=replace(sol.inputs, order=1), second_order=None, third_order=None)
    tag = "r3" if getattr(out, "third_order", None) else ("r2" if out.second_order else "r1")
    return out, tag


def _vmex_forces(problem: Any, eq_vmex: Any) -> dict[str, Any]:
    sol = getattr(eq_vmex, "solution", None)
    state, runtime = getattr(sol, "state", None), getattr(sol, "runtime", None)
    if state is None or runtime is None:
        raise RuntimeError("VMEX did not retain state and runtime required to verify convergence")
    import vmex

    _, forces, _ = vmex.implicit.evaluate_forces(state, runtime)
    fsq = _pick(forces, "fsqr fsqz fsql")
    p_in = getattr(problem, "input", None)
    tol = float(p_in.ftol_array[-1]) if p_in is not None else float(problem.ftol)
    for name, val in fsq.items():
        if not (math.isfinite(val) and 0.0 <= val <= tol):
            raise RuntimeError(f"VMEX solve did not converge ({name}={val:.3e}, ftol={tol:.3e})")
    return {"converged": True, **fsq}


def _solve_eq(cfg: dict[str, Any]) -> Any:
    eq = dict(cfg["eq"])
    is_qi = "qi" in cfg["present"] or any(k in _QIC_ONLY for k in eq)
    kind = eq.pop("kind", "qic" if is_qi else "qsc")
    disallowed = (_QSC_ONLY | _fs("rs zc")) if kind == "qic" else _QIC_ONLY
    if bad := sorted(k for k in eq if k in disallowed):
        other = "Qsc" if kind == "qic" else "Qic"
        raise ValueError(f"{other}-only key {bad[0]!r} cannot be used with kind={kind!r}")
    preset = eq.pop("preset", None)
    if preset is None and ("rc" not in eq or "zs" not in eq):
        raise ValueError("rc and zs are required")
    jax.config.update("jax_enable_x64", True)
    if cfg["solver"]:
        eq["root_options"] = nax.RootSolveOptions(**cfg["solver"])
    if kind == "qic" and "inflection_modes" in eq:
        eq["inflection_modes"] = tuple(eq["inflection_modes"])
    sol = Qic(**eq) if kind == "qic" else (Qsc.from_paper(preset, **eq) if preset else Qsc(**eq))
    if not sol.root_report.converged:
        raise ValueError("Sigma solve did not converge")
    if sol.second_order is not None and not sol.linear_report.converged:
        raise ValueError("Second-order solve did not converge")
    if (b1 := getattr(sol.second_order, "beta_1_report", None)) is not None and not b1.converged:
        raise ValueError("Second-order beta_1 solve did not converge")
    return sol


def execute_config(cfg: dict[str, Any]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run a validated NEARAX configuration and return JSON summary and NPZ arrays."""
    _preflight(cfg, None)
    sol, opt = _solve_eq(cfg), None
    if _is_on(cfg, "optimize"):
        opt = nax.optimize_B2c(sol, **_sub(cfg["optimize"], _OPT_K))
        sol = opt.solution
    res: dict[str, Any] = {
        **_pick(sol, "iota axis_length"),
        "max_elongation": float(sol.elongation.max()),
        "sigma_residual": float(sol.root_report.residual_norm),
    }
    if sol.second_order is not None:
        res.update(_pick(sol, "B20_variation r_singularity"))
    if getattr(sol, "third_order", None) is not None:
        res["flux_constraint_residual"] = float(sol.third_order.flux_constraint_residual)
    want, arr = bool(cfg["output"].get("npz")), {}
    for obj, ns in (
        (sol, _F["base"]),
        (getattr(sol, "qi", None), "B0 d d_bar alpha"),
        (sol.second_order, _F["r2"]),
        (getattr(sol, "third_order", None), "flux_constraint_coefficient X3c1 X3s1 Y3c1 Y3s1"),
    ):
        _save(arr, want, obj, ns)
    if opt is not None:
        res["optimize"] = {
            "B2c_optimal": float(opt.B2c_optimal),
            **_pick(opt.diagnostics, "weighted_l2 smooth_maximum"),
            "degenerate": bool(opt.degenerate),
        }
    d = cfg["diagnostics"]
    if d.get("b20"):
        res["b20"] = _pick(nax.b20_diagnostics(sol, **_sub(d, "smooth_maximum_power")), _F["b20"])
    if d.get("mercier"):
        res["mercier"] = _pick(nax.mercier_diagnostics(sol), _F["mercier"])
    if d.get("singularity"):
        sing = nax.singularity_diagnostics(sol, **_sub(d, "angular_resolution newton_iterations"))
        res["singularity"] = _pick(sing, "r_singularity maximum_residual_norm")
        _save(arr, want, sing, "r_singularity_vs_varphi theta_singularity_vs_varphi")
    if d.get("residuals"):
        res["second_order_max_residual"] = float(nax.second_order_residuals(sol).maximum_absolute)
    if d.get("qi_r2"):
        res["qi_r2"] = _pick(
            nax.qi_second_order_diagnostics(sol),
            "B2c_qi_deviation_max turning_point_residual"
            " B20_even_symmetry_error_max B2s_qi_odd_symmetry_error_max",
        )
    if _is_on(cfg, "field_jet"):
        jet = nax.total_field_jet(sol)
        res["field_jet"] = {
            "L_grad_grad_B_min": float(np.min(np.asarray(jet.L_grad_grad_B))),
            **_pick(jet, _F["jet"]),
        }
        _save(arr, want, jet, "hessian hessian_frenet", "field_jet_")
        _save(arr, want, jet, "L_grad_grad_B")
    if _is_on(cfg, "plasma"):
        pkw = _sub(cfg["plasma"], _PLASMA_K)
        pf = nax.plasma_field_on_axis(sol, **pkw)
        pg = nax.plasma_gradient_on_axis(sol, **pkw)
        ph = nax.plasma_hessian_on_axis(sol, **pkw)
        res["plasma"] = {
            "formal_radius": float(cfg["plasma"]["formal_radius"]),
            "enclosed_toroidal_current": float(pf.current_source.enclosed_toroidal_current),
            "max_plasma_field": float(np.max(np.linalg.norm(np.asarray(pf.field), axis=-1))),
            **_pick(pg, "maximum_divergence maximum_ampere_error"),
            "maximum_hessian_asymmetry": float(ph.maximum_derivative_asymmetry),
        }
        for obj, k in ((pf, "field"), (pg, "gradient"), (ph, "hessian")):
            _save(arr, want, obj, k, "plasma_")
    vmec_on, vmex_on = _is_on(cfg, "vmec"), _is_on(cfg, "vmex")
    exp_sol, exp_order = _export_sol(sol, cfg, vmec_on, vmex_on) if vmec_on | vmex_on else (sol, "")
    shared_r = (vmec_on and cfg["vmec"].get("r")) or (vmex_on and cfg["vmex"].get("r")) or None
    if vmec_on:
        vcfg = cfg["vmec"]
        vkw = {**_sub(vcfg, _VMEC_K), **({"r": shared_r} if shared_r is not None else {})}
        if vp := _sub(vcfg, _VMEC_P):
            vkw["parameters"] = vp
        exp = nax.to_vmec(exp_sol, vcfg["path"], **vkw)
        res["vmec"] = {
            "path": str(exp.path),
            "order": exp_order,
            "lasym": bool(exp.lasym),
            **_pick(exp, "phiedge curtor pressure_axis"),
            **_pick(exp.boundary, _F["vmec_b"]),
        }
        _save(arr, want, exp.boundary, "RBC RBS ZBC ZBS", "vmec_")
    if vmex_on:
        xkw = {**_sub(cfg["vmex"], _VMEX_K), **({"r": shared_r} if shared_r is not None else {})}
        problem = nax.to_vmex_problem(exp_sol, **xkw)
        eq_vmex = problem.solve()
        q = eq_vmex.quantities
        res["vmex"] = {
            "vmex_version": problem.vmex_version,
            "order": exp_order,
            **_vmex_forces(problem, eq_vmex),
            "iota_axis": float(q.iota[0]),
            "iota_edge": float(q.iota[-1]),
            **_pick(q, "aspect volume magnetic_well magnetic_energy thermal_energy"),
        }
        if q.quasisymmetry.size > 0:
            res["vmex"]["quasisymmetry"] = [float(v) for v in np.asarray(q.quasisymmetry)]
        _save(arr, want, q, "s iota", "vmex_")
    return res, arr


def run() -> None:
    """Print one JSON record on success and return a nonzero exit status on failure."""
    p = argparse.ArgumentParser(
        prog="nearax",
        usage="nearax case.toml [options]",
        description="Solve a Qsc or Qic case from a TOML file or --preset and print JSON.",
        formatter_class=_UsageFormatter,
    )
    for flag, hlp, extra in (
        ("case", "Path to a flat or sectioned TOML file", {"nargs": "?"}),
        ("--list-presets", "List bundled preset names", {"action": "store_true"}),
        ("--preset", "Bundled Qsc.from_paper preset name", {}),
        ("--order", "Override expansion order (1, 2, 3, r1, r2, r3)", {}),
        ("--to-vmec", "Export VMEC fixed-boundary input", {"metavar": "PATH"}),
        ("--vmex", "Solve fixed-boundary VMEX equilibrium", {"action": "store_true"}),
        ("--r", "Boundary radius r [m] for VMEC or VMEX export", {"type": float}),
        ("--json", "Write JSON report file", {"metavar": "PATH", "dest": "json_path"}),
        ("--npz", "Write NPZ array archive", {"metavar": "PATH", "dest": "npz_path"}),
        ("--pretty", "Pretty-print JSON output", {"action": "store_true"}),
        ("--set", "Override key (e.g. equilibrium.p2=-6e5)", {"action": "append", "default": []}),
    ):
        p.add_argument(flag, help=hlp, **extra)
    try:
        args = p.parse_args(sys.argv[1:])
    except SystemExit as exc:
        if exc.code == 0:
            return
        raise SystemExit(_USAGE) from exc
    if args.list_presets:
        print("\n".join(list_presets()))
        return
    if args.case is None and args.preset is None and not args.set:
        raise SystemExit(_USAGE)
    src = Path(args.case) if args.case is not None else None
    label = args.case or (f"preset:{args.preset}" if args.preset else "cli")
    try:
        cfg = parse_toml_config(tomllib.loads(src.read_text("utf-8")) if src else {})
        _apply_cli(cfg, args)
        json_p, npz_p = _preflight(cfg, src)
        result, arrays = execute_config(cfg)
        if out := {k: str(path) for k, path in (("json", json_p), ("npz", npz_p)) if path}:
            result["output"] = out
        indent = 2 if cfg["output"].get("pretty") else None
        payload = json.dumps(result, allow_nan=False, indent=indent)
        if json_p:
            json_p.parent.mkdir(parents=True, exist_ok=True)
            json_p.write_text(payload + "\n", encoding="utf-8")
        if npz_p:
            npz_p.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(npz_p, **arrays)
        print(payload)
    except (OSError, TypeError, ValueError, RuntimeError, ImportError, NotImplementedError) as exc:
        raise SystemExit(f"{label}: {exc}") from exc


def run_deprecated() -> None:
    """The old ``pyqsc-jax`` command: print a one-line notice, then run ``nearax``."""
    print("pyqsc-jax is now nearax: run nearax instead.", file=sys.stderr)
    run()
