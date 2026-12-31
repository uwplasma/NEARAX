"""Differentiable near-axis quasisymmetric and quasi-isodynamic stellarators in JAX.

All computations require 64-bit floats: enable them before importing JAX
arrays, e.g. ``jax.config.update("jax_enable_x64", True)`` or
``JAX_ENABLE_X64=1``. On JAX before 0.12, ``solvax`` installs its CPU hang
guards on import (``SOLVAX_DISABLE_CPU_HANG_GUARDS=1`` turns them off);
otherwise importing has no global side effects.
"""

import solvax  # noqa: F401  Install CPU hang guards before JAX traces NEARAX kernels.

from nearax.diagnostics import (
    B2cOptimizationResult,
    B20Diagnostics,
    b20_diagnostics,
    mercier_diagnostics,
    optimal_B2c_value,
    optimize_B2c,
    qi_second_order_diagnostics,
    singularity_diagnostics,
    total_field_jet,
)
from nearax.first_order import Qic, Qsc, solve
from nearax.geometry import Axis
from nearax.models import (
    FieldJet,
    LinearSolveReport,
    MercierDiagnostics,
    NearAxisInputs,
    NearAxisSolution,
    QiFirstOrder,
    QiInputs,
    QiSecondOrderDiagnostics,
    RootSolveReport,
    SecondOrderData,
    SingularityDiagnostics,
    ThirdOrderData,
)
from nearax.near_axis import near_axis
from nearax.plasma import (
    PlasmaCurrentSource,
    PlasmaFieldData,
    PlasmaGradientData,
    PlasmaHessianData,
    plasma_current_source,
    plasma_field_on_axis,
    plasma_gradient_on_axis,
    plasma_hessian_on_axis,
    regularized_axis_integral,
)
from nearax.second_order import (
    evaluate_qi_X2,
    project_qi_X2_splines,
    qi_turning_point_consistency,
    second_order_residuals,
)
from nearax.solvers import RootSolveOptions
from nearax.spectral import even_periodic_spline, odd_periodic_spline
from nearax.third_order import solve_third_order
from nearax.vmec import (
    VmecBoundary,
    VmecExport,
    VmecInputParameters,
    VmexEquilibrium,
    VmexProblem,
    VmexRadialQuantities,
    solve_vmex,
    to_vmec,
    to_vmex_problem,
    uniform_cylindrical_surface,
    vmec_boundary,
    vmex_radial_quantities,
)
from nearax.vmec_fit import VmecFit, from_vmec

__all__ = [
    "Axis",
    "B20Diagnostics",
    "B2cOptimizationResult",
    "FieldJet",
    "LinearSolveReport",
    "MercierDiagnostics",
    "NearAxisInputs",
    "NearAxisSolution",
    "PlasmaCurrentSource",
    "PlasmaFieldData",
    "PlasmaGradientData",
    "PlasmaHessianData",
    "QiFirstOrder",
    "QiInputs",
    "QiSecondOrderDiagnostics",
    "Qic",
    "Qsc",
    "RootSolveOptions",
    "RootSolveReport",
    "SecondOrderData",
    "SingularityDiagnostics",
    "ThirdOrderData",
    "VmecBoundary",
    "VmecExport",
    "VmecFit",
    "VmecInputParameters",
    "VmexEquilibrium",
    "VmexProblem",
    "VmexRadialQuantities",
    "b20_diagnostics",
    "evaluate_qi_X2",
    "even_periodic_spline",
    "from_vmec",
    "mercier_diagnostics",
    "near_axis",
    "odd_periodic_spline",
    "optimal_B2c_value",
    "optimize_B2c",
    "plasma_current_source",
    "plasma_field_on_axis",
    "plasma_gradient_on_axis",
    "plasma_hessian_on_axis",
    "project_qi_X2_splines",
    "qi_second_order_diagnostics",
    "qi_turning_point_consistency",
    "regularized_axis_integral",
    "second_order_residuals",
    "singularity_diagnostics",
    "solve",
    "solve_third_order",
    "solve_vmex",
    "to_vmec",
    "to_vmex_problem",
    "total_field_jet",
    "uniform_cylindrical_surface",
    "vmec_boundary",
    "vmex_radial_quantities",
]
__version__ = "0.1.1"
