"""Run one near-axis case from a flat TOML file."""

import json
import sys
import tomllib
from pathlib import Path

import jax

from pyqsc_jax import Qsc


def run() -> None:
    """Print one JSON record on success and return a nonzero exit status on failure."""
    if len(sys.argv) != 2:
        raise SystemExit("Usage: pyqsc-jax case.toml")
    path = Path(sys.argv[1])
    try:
        with path.open("rb") as stream:
            inputs = tomllib.load(stream)
        if "root_options" in inputs:
            raise ValueError("Use the Python API for root_options")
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
        print(json.dumps(result, allow_nan=False))
    except (OSError, TypeError, ValueError) as exc:
        raise SystemExit(f"{path}: {exc}") from exc
