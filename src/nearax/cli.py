"""Command-line and TOML driver for all NEARAX features."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import jax
import numpy as np

from nearax import (
    Qic,
    Qsc,
    RootSolveOptions,
    b20_diagnostics,
    mercier_diagnostics,
    optimize_B2c,
    plasma_field_on_axis,
    plasma_gradient_on_axis,
    plasma_hessian_on_axis,
    second_order_residuals,
    singularity_diagnostics,
    solve_third_order,
    to_vmec,
    to_vmex_problem,
    total_field_jet,
)
from nearax.first_order import _paper_inputs
from nearax.models import QI_LABELS

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

_USAGE = "Usage: nearax case.toml [options]"

_SECTIONS = frozenset(
    {
        "equilibrium",
        "axis",
        "qi",
        "second_order",
        "solver",
        "optimize",
        "diagnostics",
        "field_jet",
        "plasma",
        "vmec",
        "vmex",
        "output",
    }
)

_AXIS_KEYS = frozenset({"rc", "rs", "zc", "zs", "nfp"})
_COMMON_KEYS = frozenset({"nphi", "sG", "spsi", "order", "diagnostics", "sigma0", "I2", "p2"})
_QSC_ONLY_KEYS = frozenset({"preset", "etabar", "B0", "B2c", "B2s"})
_QIC_ONLY_KEYS = frozenset(
    {
        "B0_vals",
        "d_svals",
        "d_over_curvature",
        "d_over_curvature_spline",
        "k_second_order_SS",
        "omn_method",
        "k_buffer",
        "p_buffer",
        "label_svals",
        "delta",
        "inflection_modes",
        "X2c_vals",
        "X2s_vals",
    }
)
_FLAT_KEYS = frozenset({"kind"}) | _AXIS_KEYS | _COMMON_KEYS | _QSC_ONLY_KEYS | _QIC_ONLY_KEYS

_SECTION_KEYS: dict[str, frozenset[str]] = {
    "equilibrium": frozenset(
        {
            "kind",
            "preset",
            "order",
            "nphi",
            "sG",
            "spsi",
            "etabar",
            "B0",
            "sigma0",
            "I2",
            "p2",
            "diagnostics",
        }
    ),
    "axis": _AXIS_KEYS,
    "qi": _QIC_ONLY_KEYS,
    "second_order": frozenset({"B2c", "B2s", "p2", "I2", "X2c_vals", "X2s_vals"}),
    "solver": frozenset(
        {
            "atol",
            "rtol",
            "step_tolerance",
            "max_steps",
            "max_backtracking_steps",
            "exact_condition_number",
        }
    ),
    "optimize": frozenset({"optimize_B2c", "smooth_maximum_power", "degeneracy_tolerance"}),
    "diagnostics": frozenset(
        {
            "b20",
            "smooth_maximum_power",
            "mercier",
            "singularity",
            "angular_resolution",
            "newton_iterations",
            "residuals",
        }
    ),
    "field_jet": frozenset({"enabled"}),
    "plasma": frozenset({"enabled", "formal_radius", "angular_resolution"}),
    "vmec": frozenset(
        {
            "path",
            "r",
            "order",
            "ntheta",
            "mpol",
            "ntor",
            "ntor_max",
            "newton_iterations",
            "toroidal_angle_tolerance",
            "coefficient_tolerance",
            "delt",
            "nstep",
            "tcon0",
            "ns_array",
            "ftol_array",
            "niter_array",
        }
    ),
    "vmex": frozenset(
        {
            "enabled",
            "r",
            "qs_surfaces",
            "helicity_m",
            "helicity_n",
            "ntheta",
            "mpol",
            "ntor",
            "newton_iterations",
            "toroidal_angle_tolerance",
            "ns_array",
            "ftol_array",
            "ftol",
            "max_iterations",
            "adjoint_tol",
            "multigrid",
        }
    ),
    "output": frozenset({"json", "npz", "pretty"}),
}

_NUMBER_LIST_KEYS = frozenset(
    {
        "rc",
        "rs",
        "zc",
        "zs",
        "B0_vals",
        "d_svals",
        "label_svals",
        "X2c_vals",
        "d_over_curvature_spline",
    }
)
_SCALAR_OR_LIST_KEYS = frozenset({"d_over_curvature", "X2s_vals"})
_INT_KEYS = frozenset({"nfp", "nphi", "sG", "spsi", "k_buffer", "p_buffer"})
_NUMBER_KEYS = frozenset(
    {"etabar", "sigma0", "B0", "I2", "B2s", "B2c", "p2", "k_second_order_SS", "delta"}
)


def list_presets() -> list[str]:
    """Return sorted names of all bundled paper presets."""

    return sorted(_paper_inputs())


def _is_bool(value: Any) -> bool:
    return type(value) is bool


def _is_int(value: Any) -> bool:
    return type(value) is int


def _number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _number_list(value: Any, *, min_len: int = 0) -> bool:
    return isinstance(value, list) and len(value) >= min_len and all(_number(v) for v in value)


def _int_list(value: Any, *, min_len: int = 0) -> bool:
    return isinstance(value, list) and len(value) >= min_len and all(_is_int(v) for v in value)


def _validate_equilibrium_field(key: str, value: Any) -> None:
    if key == "kind":
        if type(value) is not str or value not in ("qsc", "qic"):
            raise ValueError("kind must be 'qsc' or 'qic'")
    elif key == "preset":
        if type(value) is not str or not value:
            raise ValueError("preset must be a nonempty string")
    elif key in _NUMBER_LIST_KEYS:
        min_len = 2 if key == "d_over_curvature_spline" else 0
        if not _number_list(value, min_len=min_len):
            suffix = " of at least 2 finite numbers" if min_len else " of finite numbers"
            raise ValueError(f"{key} must be an array{suffix}")
    elif key in _SCALAR_OR_LIST_KEYS:
        if not (_number(value) or _number_list(value, min_len=1)):
            raise ValueError(f"{key} must be a finite number or a nonempty array of finite numbers")
    elif key in _INT_KEYS:
        if not _is_int(value):
            raise ValueError(f"{key} must be an integer")
    elif key == "order":
        if type(value) not in (int, str) or value not in (1, 2, 3, "r1", "r2", "r3"):
            raise ValueError("order must be 1, 2, 3, 'r1', 'r2' or 'r3'")
    elif key == "diagnostics":
        if not _is_bool(value):
            raise ValueError("diagnostics must be a boolean")
    elif key == "omn_method":
        if type(value) is not str or value not in QI_LABELS:
            allowed = ", ".join(sorted(QI_LABELS))
            raise ValueError(f"omn_method must be one of: {allowed}")
    elif key == "inflection_modes":
        if not (_int_list(value, min_len=2) and len(value) == 2):
            raise ValueError("inflection_modes must be an array of two integers")
    elif key in _NUMBER_KEYS:
        if not _number(value):
            raise ValueError(f"{key} must be a finite number")
    else:
        raise ValueError(f"Unsupported TOML key {key!r}. See the Python Qsc/Qic API.")


def _validate_section(section: str, data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError(f"[{section}] must be a TOML table")
    allowed = _SECTION_KEYS[section]
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"Unsupported TOML key '{section}.{unknown[0]}'")

    if section in ("equilibrium", "axis", "qi", "second_order"):
        for key, value in data.items():
            _validate_equilibrium_field(key, value)
        return dict(data)

    if section == "solver":
        for key, value in data.items():
            if key in ("atol", "rtol", "step_tolerance"):
                if not (_number(value) and value >= 0):
                    raise ValueError(f"{key} must be a nonnegative finite number")
            elif key in ("max_steps", "max_backtracking_steps"):
                if not (_is_int(value) and value >= 0):
                    raise ValueError(f"{key} must be a nonnegative integer")
            elif key == "exact_condition_number":
                if not _is_bool(value):
                    raise ValueError("exact_condition_number must be a boolean")
        return dict(data)

    if section == "optimize":
        for key, value in data.items():
            if key == "optimize_B2c":
                if not _is_bool(value):
                    raise ValueError("optimize_B2c must be a boolean")
            elif key == "smooth_maximum_power":
                if not (_is_int(value) and value >= 2):
                    raise ValueError("smooth_maximum_power must be an integer >= 2")
            elif key == "degeneracy_tolerance":
                if not (_number(value) and value >= 0):
                    raise ValueError("degeneracy_tolerance must be a nonnegative finite number")
        return dict(data)

    if section == "diagnostics":
        for key, value in data.items():
            if key in ("b20", "mercier", "singularity", "residuals"):
                if not _is_bool(value):
                    raise ValueError(f"{key} must be a boolean")
            elif key == "smooth_maximum_power":
                if not (_is_int(value) and value >= 2):
                    raise ValueError("smooth_maximum_power must be an integer >= 2")
            elif key == "angular_resolution":
                if not (_is_int(value) and value >= 8):
                    raise ValueError("angular_resolution must be an integer >= 8")
            elif key == "newton_iterations":
                if not (_is_int(value) and value >= 0):
                    raise ValueError("newton_iterations must be a nonnegative integer")
        return dict(data)

    if section == "field_jet":
        if "enabled" in data and not _is_bool(data["enabled"]):
            raise ValueError("enabled must be a boolean")
        return dict(data)

    if section == "plasma":
        for key, value in data.items():
            if key == "enabled":
                if not _is_bool(value):
                    raise ValueError("enabled must be a boolean")
            elif key == "formal_radius":
                if not (_number(value) and value > 0):
                    raise ValueError("formal_radius must be a positive finite number")
            elif key == "angular_resolution":
                if not (_is_int(value) and value >= 8):
                    raise ValueError("angular_resolution must be an integer >= 8")
        return dict(data)

    if section == "vmec":
        for key, value in data.items():
            if key == "path":
                if type(value) is not str or not value:
                    raise ValueError("path must be a nonempty string")
            elif key == "order":
                if type(value) is not str or value not in ("auto", "solution", "r1", "r2", "r3"):
                    raise ValueError("vmec.order must be 'auto', 'solution', 'r1', 'r2', or 'r3'")
            elif key in ("r", "delt", "tcon0"):
                if not (_number(value) and value > 0):
                    raise ValueError(f"{key} must be a positive finite number")
            elif key in ("toroidal_angle_tolerance", "coefficient_tolerance"):
                if not (_number(value) and value >= 0):
                    raise ValueError(f"{key} must be a nonnegative finite number")
            elif key in ("ntheta", "mpol", "newton_iterations", "nstep"):
                if not (_is_int(value) and value >= 1):
                    raise ValueError(f"{key} must be a positive integer")
            elif key in ("ntor", "ntor_max"):
                if not (_is_int(value) and value >= 0):
                    raise ValueError(f"{key} must be a nonnegative integer")
            elif key in ("ns_array", "niter_array"):
                if not _int_list(value, min_len=1):
                    raise ValueError(f"{key} must be a nonempty array of integers")
            elif key == "ftol_array":
                if not _number_list(value, min_len=1):
                    raise ValueError("ftol_array must be a nonempty array of finite numbers")
        return dict(data)

    if section == "vmex":
        for key, value in data.items():
            if key in ("enabled", "multigrid"):
                if not _is_bool(value):
                    raise ValueError(f"{key} must be a boolean")
            elif key in ("r", "ftol", "adjoint_tol"):
                if not (_number(value) and value > 0):
                    raise ValueError(f"{key} must be a positive finite number")
            elif key == "toroidal_angle_tolerance":
                if not (_number(value) and value >= 0):
                    raise ValueError("toroidal_angle_tolerance must be a nonnegative finite number")
            elif key == "qs_surfaces":
                if not _number_list(value, min_len=0):
                    raise ValueError("qs_surfaces must be an array of finite numbers")
            elif key in ("helicity_m", "helicity_n"):
                if not _is_int(value):
                    raise ValueError(f"{key} must be an integer")
            elif key in ("ntheta", "mpol", "newton_iterations", "max_iterations"):
                if not (_is_int(value) and value >= 1):
                    raise ValueError(f"{key} must be a positive integer")
            elif key == "ntor":
                if not (_is_int(value) and value >= 0):
                    raise ValueError("ntor must be a nonnegative integer")
            elif key == "ns_array":
                if not _int_list(value, min_len=1):
                    raise ValueError("ns_array must be a nonempty array of integers")
            elif key == "ftol_array":
                if not _number_list(value, min_len=1):
                    raise ValueError("ftol_array must be a nonempty array of finite numbers")
        return dict(data)

    # output section
    for key, value in data.items():
        if key in ("json", "npz"):
            if type(value) is not str or not value:
                raise ValueError(f"{key} must be a nonempty string")
        elif key == "pretty":
            if not _is_bool(value):
                raise ValueError("pretty must be a boolean")
    return dict(data)


def _merge_equilibrium_fields(target: dict[str, Any], source: dict[str, Any]) -> None:
    for key, value in source.items():
        if key in target:
            raise ValueError(f"Duplicate TOML key {key!r} across sections")
        target[key] = value


def parse_toml_config(raw: dict[str, Any]) -> dict[str, Any]:
    """Validate flat and sectioned TOML inputs into a normalized config dict."""

    eq_fields: dict[str, Any] = {}
    sections: dict[str, dict[str, Any]] = {}
    has_qi_section = False

    for key, value in raw.items():
        if key in _SECTIONS and not (key == "diagnostics" and not isinstance(value, dict)):
            validated = _validate_section(key, value)
            if key in ("equilibrium", "axis", "qi", "second_order"):
                if key == "qi":
                    has_qi_section = True
                _merge_equilibrium_fields(eq_fields, validated)
            else:
                sections[key] = validated
        elif key in _FLAT_KEYS:
            _validate_equilibrium_field(key, value)
            _merge_equilibrium_fields(eq_fields, {key: value})
        else:
            raise ValueError(f"Unsupported TOML key {key!r}. See the Python Qsc/Qic API.")

    return {
        "eq": eq_fields,
        "has_qi_section": has_qi_section,
        "solver": sections.get("solver", {}),
        "optimize": sections.get("optimize", {}),
        "diagnostics": sections.get("diagnostics", {}),
        "field_jet": sections.get("field_jet", {}),
        "plasma": sections.get("plasma", {}),
        "vmec": sections.get("vmec", {}),
        "vmex": sections.get("vmex", {}),
        "output": sections.get("output", {}),
    }


def _parse_order_arg(text: str) -> int | str:
    if text in ("1", "2", "3"):
        return int(text)
    if text in ("r1", "r2", "r3"):
        return text
    raise argparse.ArgumentTypeError("order must be 1, 2, 3, 'r1', 'r2' or 'r3'")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nearax",
        usage="nearax case.toml [options]",
        description=(
            "Solve a near-axis Qsc or Qic case from a TOML file or bundled preset and print JSON."
        ),
        add_help=False,
    )
    parser.add_argument("-h", "--help", action="store_true", help="Show this help message and exit")
    parser.add_argument("case", nargs="?", help="Path to a flat or sectioned TOML configuration")
    parser.add_argument(
        "--list-presets", action="store_true", help="List bundled Qsc.from_paper preset names"
    )
    parser.add_argument("--preset", help="Bundled Qsc.from_paper preset name")
    parser.add_argument("--kind", choices=("qsc", "qic"), help="Equilibrium type (qsc or qic)")
    parser.add_argument("--order", type=_parse_order_arg, help="Expansion order (r1, r2, r3)")
    parser.add_argument("--nphi", type=int, help="Odd toroidal grid size per field period")
    parser.add_argument("--etabar", type=float, help="First-order QS etabar")
    parser.add_argument("--B0", type=float, help="On-axis magnetic field B0 [T]")
    parser.add_argument("--sigma0", type=float, help="Initial sigma(0)")
    parser.add_argument("--I2", type=float, help="Second-order toroidal current I2 [T/m]")
    parser.add_argument("--p2", type=float, help="Second-order pressure gradient p2 [Pa/m^2]")
    parser.add_argument("--B2c", type=float, help="Second-order QS B2c")
    parser.add_argument("--B2s", type=float, help="Second-order QS B2s")
    parser.add_argument("--omn-method", choices=sorted(QI_LABELS), help="QI label method")
    parser.add_argument("--k-buffer", type=int, help="QI buffer/Fourier order k_buffer")
    parser.add_argument("--p-buffer", type=int, help="QI non-zone-smoother power p_buffer")
    parser.add_argument("--delta", type=float, help="QI buffer width delta")
    parser.add_argument(
        "--diagnostics", action="store_true", help="Attach full diagnostics during solve"
    )
    parser.add_argument("--b20", action="store_true", help="Include B20 diagnostics in JSON")
    parser.add_argument("--mercier", action="store_true", help="Include Mercier diagnostics")
    parser.add_argument(
        "--singularity", action="store_true", help="Include detailed singularity diagnostics"
    )
    parser.add_argument(
        "--residuals", action="store_true", help="Include second-order equation residuals"
    )
    parser.add_argument("--field-jet", action="store_true", help="Include total field-jet summary")
    parser.add_argument(
        "--plasma-radius", type=float, help="Compute on-axis plasma field split at formal radius"
    )
    parser.add_argument(
        "--plasma-angular-resolution",
        type=int,
        default=None,
        help="Angular resolution for plasma field split",
    )
    parser.add_argument(
        "--optimize-b2c", action="store_true", help="Analytically eliminate B2c (QS r2/r3)"
    )
    parser.add_argument("--to-vmec", metavar="PATH", help="Write VMEC fixed-boundary input file")
    parser.add_argument("--r", type=float, help="Boundary radius r [m] for VMEC or VMEX")
    parser.add_argument(
        "--vmec-order",
        choices=("auto", "solution", "r1", "r2", "r3"),
        help="Order used when exporting VMEC boundary (default: auto, uses r3 when available)",
    )
    parser.add_argument("--vmex", action="store_true", help="Solve fixed-boundary VMEX equilibrium")
    parser.add_argument("--json", metavar="PATH", dest="json_path", help="Write JSON report file")
    parser.add_argument("--npz", metavar="PATH", dest="npz_path", help="Write NPZ array archive")
    parser.add_argument("--pretty", action="store_true", help="Pretty-print JSON output")
    return parser


def _apply_cli_overrides(config: dict[str, Any], args: argparse.Namespace) -> None:
    eq = config["eq"]
    for attr, key in (
        ("preset", "preset"),
        ("kind", "kind"),
        ("order", "order"),
        ("nphi", "nphi"),
        ("etabar", "etabar"),
        ("B0", "B0"),
        ("sigma0", "sigma0"),
        ("I2", "I2"),
        ("p2", "p2"),
        ("B2c", "B2c"),
        ("B2s", "B2s"),
        ("omn_method", "omn_method"),
        ("k_buffer", "k_buffer"),
        ("p_buffer", "p_buffer"),
        ("delta", "delta"),
    ):
        value = getattr(args, attr)
        if value is not None:
            _validate_equilibrium_field(key, value)
            eq[key] = value
    if args.diagnostics:
        eq["diagnostics"] = True
    if args.b20:
        config["diagnostics"]["b20"] = True
    if args.mercier:
        config["diagnostics"]["mercier"] = True
    if args.singularity:
        config["diagnostics"]["singularity"] = True
    if args.residuals:
        config["diagnostics"]["residuals"] = True
    if args.field_jet:
        config["field_jet"]["enabled"] = True
    if args.plasma_radius is not None:
        if not (_number(args.plasma_radius) and args.plasma_radius > 0):
            raise ValueError("formal_radius must be a positive finite number")
        config["plasma"]["enabled"] = True
        config["plasma"]["formal_radius"] = args.plasma_radius
    if args.plasma_angular_resolution is not None:
        if not (_is_int(args.plasma_angular_resolution) and args.plasma_angular_resolution >= 8):
            raise ValueError("angular_resolution must be an integer >= 8")
        config["plasma"]["angular_resolution"] = args.plasma_angular_resolution
    if args.optimize_b2c:
        config["optimize"]["optimize_B2c"] = True
    if args.to_vmec is not None:
        config["vmec"]["path"] = args.to_vmec
    if args.vmec_order is not None:
        config["vmec"]["order"] = args.vmec_order
    if args.vmex:
        config["vmex"]["enabled"] = True
    if args.r is not None:
        if not (_number(args.r) and args.r > 0):
            raise ValueError("r must be a positive finite number")
        if config["vmec"].get("path"):
            config["vmec"]["r"] = args.r
        if config["vmex"].get("enabled"):
            config["vmex"]["r"] = args.r
    if args.json_path is not None:
        config["output"]["json"] = args.json_path
    if args.npz_path is not None:
        config["output"]["npz"] = args.npz_path
    if args.pretty:
        config["output"]["pretty"] = True


def _resolve_kind(config: dict[str, Any]) -> str:
    eq = config["eq"]
    has_qic_keys = config["has_qi_section"] or any(k in _QIC_ONLY_KEYS for k in eq)
    kind = eq.get("kind")
    if kind is None:
        kind = "qic" if has_qic_keys else "qsc"
    if kind == "qic":
        bad = sorted(k for k in eq if k in _QSC_ONLY_KEYS or k in ("rs", "zc"))
        if bad:
            raise ValueError(f"Qsc-only key {bad[0]!r} cannot be used with kind='qic'")
    else:
        bad = sorted(k for k in eq if k in _QIC_ONLY_KEYS)
        if bad:
            raise ValueError(f"Qic-only key {bad[0]!r} cannot be used with kind='qsc'")
    return kind


def _collect_solution_arrays(solution: Any) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {
        "phi": np.asarray(solution.phi),
        "varphi": np.asarray(solution.varphi),
        "R0": np.asarray(solution.R0),
        "Z0": np.asarray(solution.Z0),
        "curvature": np.asarray(solution.curvature),
        "torsion": np.asarray(solution.torsion),
        "sigma": np.asarray(solution.sigma),
        "iota": np.asarray(solution.iota),
        "iotaN": np.asarray(solution.iotaN),
        "G0": np.asarray(solution.G0),
        "X1c": np.asarray(solution.X1c),
        "X1s": np.asarray(solution.X1s),
        "Y1c": np.asarray(solution.Y1c),
        "Y1s": np.asarray(solution.Y1s),
        "elongation": np.asarray(solution.elongation),
        "L_grad_B": np.asarray(solution.L_grad_B),
        "B_axis": np.asarray(solution.B_axis),
        "grad_B_axis": np.asarray(solution.grad_B_axis),
    }
    if getattr(solution, "qi", None) is not None:
        arrays["B0"] = np.asarray(solution.qi.B0)
        arrays["d"] = np.asarray(solution.qi.d)
        arrays["d_bar"] = np.asarray(solution.qi.d_bar)
        arrays["alpha"] = np.asarray(solution.qi.alpha)
    if getattr(solution, "second_order", None) is not None:
        r2 = solution.second_order
        for name in (
            "X20",
            "X2c",
            "X2s",
            "Y20",
            "Y2c",
            "Y2s",
            "Z20",
            "Z2c",
            "Z2s",
            "B20",
            "B2c",
            "B2s",
            "beta_0",
            "beta_1c",
            "beta_1s",
            "G2",
        ):
            arrays[name] = np.asarray(getattr(r2, name))
    if getattr(solution, "third_order", None) is not None:
        r3 = solution.third_order
        for name in ("flux_constraint_coefficient", "X3c1", "X3s1", "Y3c1", "Y3s1"):
            arrays[name] = np.asarray(getattr(r3, name))
    return arrays


def _vmec_solution_for_export(solution: Any, vmec_order: str) -> Any:
    if vmec_order == "solution":
        return solution
    if vmec_order == "auto":
        if getattr(solution, "second_order", None) is not None and (
            getattr(solution, "third_order", None) is None
        ):
            return solve_third_order(solution)
        return solution
    if vmec_order == "r3":
        if getattr(solution, "third_order", None) is not None:
            return solution
        if getattr(solution, "second_order", None) is None:
            raise ValueError("vmec.order='r3' requires a second- or third-order solution")
        return solve_third_order(solution)
    if vmec_order == "r2":
        if getattr(solution, "second_order", None) is None:
            raise ValueError("vmec.order='r2' requires a second-order solution")
        if getattr(solution, "third_order", None) is not None:
            from dataclasses import replace

            return replace(solution, inputs=replace(solution.inputs, order=2), third_order=None)
        return solution
    # r1
    if getattr(solution, "second_order", None) is not None:
        from dataclasses import replace

        return replace(
            solution, inputs=replace(solution.inputs, order=1), second_order=None, third_order=None
        )
    return solution


def execute_config(config: dict[str, Any]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run the validated NEARAX configuration and return JSON summary and NPZ arrays."""

    kind = _resolve_kind(config)
    eq = dict(config["eq"])
    eq.pop("kind", None)
    preset = eq.pop("preset", None)

    jax.config.update("jax_enable_x64", True)
    solver_cfg = config["solver"]
    if solver_cfg:
        eq["root_options"] = RootSolveOptions(**solver_cfg)

    if kind == "qic":
        if "inflection_modes" in eq:
            eq["inflection_modes"] = tuple(eq["inflection_modes"])
        solution = Qic(**eq)
    elif preset is not None:
        solution = Qsc.from_paper(preset, **eq)
    else:
        solution = Qsc(**eq)

    if not solution.root_report.converged:
        raise ValueError("Sigma solve did not converge")
    if solution.second_order is not None:
        if not solution.linear_report.converged:
            raise ValueError("Second-order solve did not converge")
        beta1_report = getattr(solution.second_order, "beta_1_report", None)
        if beta1_report is not None and not beta1_report.converged:
            raise ValueError("Second-order beta_1 solve did not converge")

    opt_cfg = config["optimize"]
    opt_result = None
    if opt_cfg.get("optimize_B2c", False):
        opt_kwargs = {k: v for k, v in opt_cfg.items() if k != "optimize_B2c"}
        opt_result = optimize_B2c(solution, **opt_kwargs)
        solution = opt_result.solution

    result: dict[str, Any] = {
        "iota": float(solution.iota),
        "axis_length": float(solution.axis_length),
        "max_elongation": float(solution.elongation.max()),
        "sigma_residual": float(solution.root_report.residual_norm),
    }
    if solution.second_order is not None:
        result["B20_variation"] = float(solution.B20_variation)
        result["r_singularity"] = float(solution.r_singularity)
    if getattr(solution, "third_order", None) is not None:
        result["flux_constraint_residual"] = float(solution.third_order.flux_constraint_residual)

    arrays: dict[str, np.ndarray] = {}
    want_npz = bool(config["output"].get("npz"))
    if want_npz:
        arrays.update(_collect_solution_arrays(solution))

    if opt_result is not None:
        result["optimize"] = {
            "B2c_optimal": float(opt_result.B2c_optimal),
            "weighted_l2": float(opt_result.diagnostics.weighted_l2),
            "smooth_maximum": float(opt_result.diagnostics.smooth_maximum),
            "degenerate": bool(opt_result.degenerate),
        }

    diag_cfg = config["diagnostics"]
    if diag_cfg.get("b20", False):
        b20_kwargs = {}
        if "smooth_maximum_power" in diag_cfg:
            b20_kwargs["smooth_maximum_power"] = diag_cfg["smooth_maximum_power"]
        b20 = b20_diagnostics(solution, **b20_kwargs)
        result["b20"] = {
            "weighted_mean": float(b20.weighted_mean),
            "weighted_l2": float(b20.weighted_l2),
            "smooth_maximum": float(b20.smooth_maximum),
            "grid_maximum": float(b20.grid_maximum),
            "peak_to_peak": float(b20.peak_to_peak),
            "nonzero_fourier_norm": float(b20.nonzero_fourier_norm),
            "fourier_tail_ratio": float(b20.fourier_tail_ratio),
        }

    if diag_cfg.get("mercier", False):
        mercier = mercier_diagnostics(solution)
        result["mercier"] = {
            "d2_volume_d_psi2": float(mercier.d2_volume_d_psi2),
            "DGeod_times_r2": float(mercier.DGeod_times_r2),
            "DWell_times_r2": float(mercier.DWell_times_r2),
            "DMerc_times_r2": float(mercier.DMerc_times_r2),
        }

    if diag_cfg.get("singularity", False):
        sing_kwargs = {
            k: diag_cfg[k] for k in ("angular_resolution", "newton_iterations") if k in diag_cfg
        }
        sing = singularity_diagnostics(solution, **sing_kwargs)
        result["singularity"] = {
            "r_singularity": float(sing.r_singularity),
            "maximum_residual_norm": float(sing.maximum_residual_norm),
        }
        if want_npz:
            arrays["r_singularity_vs_varphi"] = np.asarray(sing.r_singularity_vs_varphi)
            arrays["theta_singularity_vs_varphi"] = np.asarray(sing.theta_singularity_vs_varphi)

    if diag_cfg.get("residuals", False):
        residuals = second_order_residuals(solution)
        result["second_order_max_residual"] = float(residuals.maximum_absolute)

    if config["field_jet"].get("enabled", False):
        jet = total_field_jet(solution)
        result["field_jet"] = {
            "L_grad_grad_B_min": float(np.min(np.asarray(jet.L_grad_grad_B))),
            "grad_grad_B_inverse_scale_length": float(jet.grad_grad_B_inverse_scale_length),
            "maximum_field_error": float(jet.maximum_field_error),
            "maximum_gradient_error": float(jet.maximum_gradient_error),
            "maximum_divergence": float(jet.maximum_divergence),
            "maximum_derivative_asymmetry": float(jet.maximum_derivative_asymmetry),
            "maximum_divergence_gradient": float(jet.maximum_divergence_gradient),
        }
        if want_npz:
            arrays["field_jet_hessian"] = np.asarray(jet.hessian)
            arrays["field_jet_hessian_frenet"] = np.asarray(jet.hessian_frenet)
            arrays["L_grad_grad_B"] = np.asarray(jet.L_grad_grad_B)

    plasma_cfg = config["plasma"]
    if plasma_cfg.get("enabled", False):
        if "formal_radius" not in plasma_cfg:
            raise ValueError("plasma.formal_radius is required when plasma.enabled is true")
        p_kwargs: dict[str, Any] = {"formal_radius": plasma_cfg["formal_radius"]}
        if "angular_resolution" in plasma_cfg:
            p_kwargs["angular_resolution"] = plasma_cfg["angular_resolution"]
        p_field = plasma_field_on_axis(solution, **p_kwargs)
        p_grad = plasma_gradient_on_axis(solution, **p_kwargs)
        p_hess = plasma_hessian_on_axis(solution, **p_kwargs)
        result["plasma"] = {
            "formal_radius": float(plasma_cfg["formal_radius"]),
            "enclosed_toroidal_current": float(p_field.current_source.enclosed_toroidal_current),
            "max_plasma_field": float(np.max(np.linalg.norm(np.asarray(p_field.field), axis=-1))),
            "maximum_divergence": float(p_grad.maximum_divergence),
            "maximum_ampere_error": float(p_grad.maximum_ampere_error),
            "maximum_hessian_asymmetry": float(p_hess.maximum_derivative_asymmetry),
        }
        if want_npz:
            arrays["plasma_field"] = np.asarray(p_field.field)
            arrays["plasma_gradient"] = np.asarray(p_grad.gradient)
            arrays["plasma_hessian"] = np.asarray(p_hess.hessian)

    vmec_cfg = config["vmec"]
    if vmec_cfg:
        if "path" not in vmec_cfg:
            raise ValueError("vmec.path is required when [vmec] is configured")
        vmec_order = vmec_cfg.get("order", "auto")
        export_solution = _vmec_solution_for_export(solution, vmec_order)
        param_keys = ("delt", "nstep", "tcon0", "ns_array", "ftol_array", "niter_array")
        vmec_params = {k: vmec_cfg[k] for k in param_keys if k in vmec_cfg}
        export_kwargs = {
            k: vmec_cfg[k]
            for k in (
                "r",
                "ntheta",
                "mpol",
                "ntor",
                "ntor_max",
                "newton_iterations",
                "toroidal_angle_tolerance",
                "coefficient_tolerance",
            )
            if k in vmec_cfg
        }
        if vmec_params:
            export_kwargs["parameters"] = vmec_params
        exported = to_vmec(export_solution, vmec_cfg["path"], **export_kwargs)
        result["vmec"] = {
            "path": str(exported.path),
            "order": (
                "r3"
                if export_solution.third_order is not None
                else ("r2" if export_solution.second_order is not None else "r1")
            ),
            "phiedge": float(exported.phiedge),
            "curtor": float(exported.curtor),
            "pressure_axis": float(exported.pressure_axis),
            "lasym": bool(exported.lasym),
            "max_phi_residual": float(exported.boundary.maximum_toroidal_angle_residual),
            "max_R_error": float(exported.boundary.maximum_R_reconstruction_error),
            "max_Z_error": float(exported.boundary.maximum_Z_reconstruction_error),
        }
        if want_npz:
            arrays["vmec_RBC"] = np.asarray(exported.boundary.RBC)
            arrays["vmec_ZBS"] = np.asarray(exported.boundary.ZBS)

    vmex_cfg = config["vmex"]
    if vmex_cfg.get("enabled", False):
        vmex_kwargs = {k: v for k, v in vmex_cfg.items() if k != "enabled"}
        problem = to_vmex_problem(solution, **vmex_kwargs)
        eq_vmex = problem.solve()
        q = eq_vmex.quantities
        result["vmex"] = {
            "vmex_version": problem.vmex_version,
            "iota_axis": float(q.iota[0]),
            "iota_edge": float(q.iota[-1]),
            "aspect": float(q.aspect),
            "volume": float(q.volume),
            "magnetic_well": float(q.magnetic_well),
            "magnetic_energy": float(q.magnetic_energy),
            "thermal_energy": float(q.thermal_energy),
        }
        if q.quasisymmetry.size > 0:
            result["vmex"]["quasisymmetry"] = [float(v) for v in np.asarray(q.quasisymmetry)]
        if want_npz:
            arrays["vmex_s"] = np.asarray(q.s)
            arrays["vmex_iota"] = np.asarray(q.iota)

    return result, arrays


def _empty_config() -> dict[str, Any]:
    return {
        "eq": {},
        "has_qi_section": False,
        "solver": {},
        "optimize": {},
        "diagnostics": {},
        "field_jet": {},
        "plasma": {},
        "vmec": {},
        "vmex": {},
        "output": {},
    }


def run() -> None:
    """Print one JSON record on success and return a nonzero exit status on failure."""

    argv = sys.argv[1:]
    if not argv:
        raise SystemExit(_USAGE)
    if argv in (["-h"], ["--help"]):
        print("Usage: nearax case.toml [options]")
        print(
            "Solve a near-axis Qsc or Qic case from a TOML file or --preset and print JSON.\n"
            "Run 'nearax --list-presets' to see bundled configurations."
        )
        return

    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        raise SystemExit(_USAGE) from exc

    if args.help:
        print("Usage: nearax case.toml [options]")
        parser.print_help()
        return

    if args.list_presets:
        for name in list_presets():
            print(name)
        return

    if args.case is None and args.preset is None:
        raise SystemExit(_USAGE)

    label = args.case if args.case is not None else f"preset:{args.preset}"
    try:
        if args.case is not None:
            path = Path(args.case)
            with path.open("rb") as stream:
                raw = tomllib.load(stream)
            config = parse_toml_config(raw)
        else:
            config = _empty_config()
        _apply_cli_overrides(config, args)
        result, arrays = execute_config(config)
        indent = 2 if config["output"].get("pretty", False) else None
        payload = json.dumps(result, allow_nan=False, indent=indent)
        if json_out := config["output"].get("json"):
            out_path = Path(json_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(payload + "\n", encoding="utf-8")
        if npz_out := config["output"].get("npz"):
            npz_path = Path(npz_out)
            npz_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(npz_path, **arrays)
        print(payload)
    except (OSError, TypeError, ValueError, RuntimeError, ImportError, NotImplementedError) as exc:
        raise SystemExit(f"{label}: {exc}") from exc


def run_deprecated() -> None:
    """The old ``pyqsc-jax`` command: print a one-line notice, then run ``nearax``."""

    print("pyqsc-jax is now nearax: run nearax instead.", file=sys.stderr)
    run()
