# API reference

The public API is the set of names exported by `nearax` (its `__all__`). Everything
else is internal and may change. Units and scope are stated in each docstring, and all
functions need 64-bit JAX.

## Solving

```{eval-rst}
.. autofunction:: nearax.solve
.. autofunction:: nearax.Qsc
.. autofunction:: nearax.Qic
.. autoclass:: nearax.Axis
   :members: stellarator_symmetric, from_dofs, dofs, nfourier, with_dofs, stellarator_symmetry_residual
.. autoclass:: nearax.RootSolveOptions
.. autofunction:: nearax.solve_third_order
.. autofunction:: nearax.second_order_residuals
```

## Results and reports

```{eval-rst}
.. autoclass:: nearax.NearAxisSolution
   :members: with_diagnostics
   :undoc-members: false
.. autoclass:: nearax.NearAxisInputs
   :no-members:
.. autoclass:: nearax.QiInputs
   :no-members:
.. autoclass:: nearax.QiFirstOrder
   :no-members:
.. autoclass:: nearax.SecondOrderData
   :no-members:
.. autoclass:: nearax.ThirdOrderData
   :no-members:
.. autoclass:: nearax.RootSolveReport
   :no-members:
.. autoclass:: nearax.LinearSolveReport
   :no-members:
```

## Diagnostics

```{eval-rst}
.. autofunction:: nearax.total_field_jet
.. autofunction:: nearax.singularity_diagnostics
.. autofunction:: nearax.mercier_diagnostics
.. autofunction:: nearax.b20_diagnostics
.. autofunction:: nearax.optimize_B2c
.. autofunction:: nearax.optimal_B2c_value
.. autoclass:: nearax.FieldJet
   :no-members:
.. autoclass:: nearax.SingularityDiagnostics
   :no-members:
.. autoclass:: nearax.MercierDiagnostics
   :no-members:
.. autoclass:: nearax.B20Diagnostics
   :no-members:
.. autoclass:: nearax.B2cOptimizationResult
   :no-members:
```

## Plasma field

```{eval-rst}
.. autofunction:: nearax.plasma_current_source
.. autofunction:: nearax.regularized_axis_integral
.. autofunction:: nearax.plasma_field_on_axis
.. autofunction:: nearax.plasma_gradient_on_axis
.. autofunction:: nearax.plasma_hessian_on_axis
.. autoclass:: nearax.PlasmaCurrentSource
   :no-members:
.. autoclass:: nearax.PlasmaFieldData
   :no-members:
.. autoclass:: nearax.PlasmaGradientData
   :no-members:
.. autoclass:: nearax.PlasmaHessianData
   :no-members:
```

## VMEC and VMEX

```{eval-rst}
.. autofunction:: nearax.to_vmec
.. autofunction:: nearax.vmec_boundary
.. autofunction:: nearax.uniform_cylindrical_surface
.. autofunction:: nearax.from_vmec
.. autoclass:: nearax.VmecFit
   :members: mean, deviation, surface_field_strength
.. autoclass:: nearax.VmecBoundary
   :no-members:
.. autoclass:: nearax.VmecExport
   :no-members:
.. autoclass:: nearax.VmecInputParameters
   :no-members:
.. autofunction:: nearax.to_vmex_problem
.. autofunction:: nearax.solve_vmex
.. autofunction:: nearax.vmex_radial_quantities
.. autoclass:: nearax.VmexProblem
   :members: finite_beta, parameters_for, quantities, solve
.. autoclass:: nearax.VmexEquilibrium
   :no-members:
.. autoclass:: nearax.VmexRadialQuantities
   :no-members:
```

## ESSOS adapter and plotting

`near_axis` is in `__all__`. Import plotting functions from `nearax.plotting`.

```{eval-rst}
.. autoclass:: nearax.near_axis.near_axis
   :members: dofs, x, get_boundary, to_vmec, plot, B_mag, to_vtk
.. automodule:: nearax.plotting
   :members: plot_axis, surface_coordinates, surface_field_strength, surface_normal_field_error, plot_surface_3d, plot_b_contours, plot_vmec_fit, set_axes_equal, plot_b20, plot_field_split_components, plot_field_jet_norms, field_split_frenet_components
```
