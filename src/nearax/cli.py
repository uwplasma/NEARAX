"""Run one near-axis case from a flat TOML file."""

import json
import math
import sys
from pathlib import Path

import jax

from nearax import Qsc

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

_USAGE = "Usage: nearax case.toml"


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _validate(inputs):
    """Reject implicit Python coercions before passing TOML values to JAX."""
    for key, value in inputs.items():
        if key in ("rc", "rs", "zc", "zs"):
            if not isinstance(value, list) or not all(map(_number, value)):
                raise ValueError(f"{key} must be an array of finite numbers")
        elif key in ("nfp", "nphi", "sG", "spsi"):
            if type(value) is not int:
                raise ValueError(f"{key} must be an integer")
        elif key == "order":
            if type(value) not in (int, str) or value not in (1, 2, 3, "r1", "r2", "r3"):
                raise ValueError("order must be 1, 2, 3, 'r1', 'r2' or 'r3'")
        elif key == "diagnostics":
            if not isinstance(value, bool):
                raise ValueError("diagnostics must be a boolean")
        elif key in ("etabar", "sigma0", "B0", "I2", "B2s", "B2c", "p2"):
            if not _number(value):
                raise ValueError(f"{key} must be a finite number")
        else:
            raise ValueError(f"Unsupported TOML key {key!r}. See the Python Qsc API.")


def run() -> None:
    """Print one JSON record on success and return a nonzero exit status on failure."""
    if len(sys.argv) != 2:
        raise SystemExit(_USAGE)
    if sys.argv[1] in ("-h", "--help"):
        print(_USAGE)
        print("Solve one flat TOML case with Qsc inputs (rc and zs required) and print JSON.")
        return
    path = Path(sys.argv[1])
    try:
        with path.open("rb") as stream:
            inputs = tomllib.load(stream)
        _validate(inputs)
        jax.config.update("jax_enable_x64", True)
        solution = Qsc(**inputs)
        if not solution.root_report.converged:
            raise ValueError("Sigma solve did not converge")
        result = {
            "iota": float(solution.iota),
            "axis_length": float(solution.axis_length),
            "max_elongation": float(solution.elongation.max()),
            "sigma_residual": float(solution.root_report.residual_norm),
        }
        if solution.second_order is not None:
            if not solution.linear_report.converged:
                raise ValueError("Second-order solve did not converge")
            result["B20_variation"] = float(solution.B20_variation)
            result["r_singularity"] = float(solution.r_singularity)
        if solution.third_order is not None:
            result["flux_constraint_residual"] = float(
                solution.third_order.flux_constraint_residual
            )
        print(json.dumps(result, allow_nan=False))
    except (OSError, TypeError, ValueError) as exc:
        raise SystemExit(f"{path}: {exc}") from exc


def run_deprecated() -> None:
    """The old ``pyqsc-jax`` command: print a one-line notice, then run ``nearax``."""
    print("pyqsc-jax is now nearax: run nearax instead.", file=sys.stderr)
    run()
