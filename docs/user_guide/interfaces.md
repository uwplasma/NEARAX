# VMEX and ESSOS interfaces

## VMEC input files

```python
export = nax.to_vmec(solution, "input.qa", r=0.005, mpol=12, ntor=14,
                     parameters={"ns_array": (15, 31), "ftol_array": (1e-13, 1e-16),
                                 "niter_array": (5000, 20000)})
export.boundary.maximum_R_reconstruction_error
```

Use `order="r3"` on `Qsc` or `Qic` when constructing finite-radius boundaries so the
$O(r^3)$ flux-surface consistency correction is included ({doc}`../theory/third_order`).
`to_vmec` writes a fixed-boundary `&INDATA` file and returns a
{class}`~nearax.VmecExport` with the path, the {class}`~nearax.VmecBoundary`, the
profile values and `lasym`. The returned Fourier coefficients and reconstruction
errors reflect the modes written after symmetry and tolerance filtering. The sampled
`R` and `Z` remain the original surface. Use {func}`~nearax.vmec_boundary` for the
unfiltered projection. The exporter raises before writing if the boundary angle inversion
fails. Reduce `r` or raise `newton_iterations`. See {doc}`../theory/vmec` for the
algorithm, the file contents and the `MPOL = mpol + 1` convention.
{func}`~nearax.vmec_boundary` is the jittable, differentiable part without file I/O.

## VMEX: differentiable fixed-boundary equilibria

[VMEX](https://github.com/uwplasma/vmex) is a JAX implementation of VMEC with implicit
derivatives. Install it separately (`python -m pip install vmex`) when needed. It is imported only when one of
these functions is called.

```python
problem = nax.to_vmex_problem(solution, r=0.02, qs_surfaces=(0.25, 0.5, 0.75, 1.0),
                              mpol=6, ntor=6, ns_array=(15, 31))
result = problem.solve()                  # VmexEquilibrium: raw VMEX solution + quantities
q = result.quantities                     # VmexRadialQuantities
q.iota, q.quasisymmetry, q.magnetic_well, q.aspect, q.volume

# gradient through VMEX's converged fixed point
well, grad = jax.value_and_grad(
    lambda p: nax.vmex_radial_quantities(problem, p).magnetic_well)(problem.parameters)
```

{func}`~nearax.to_vmex_problem` builds the boundary, pressure (`AM`), current (`CURTOR`)
and flux (`PHIEDGE`) exactly as `to_vmec` does and returns a reusable
{class}`~nearax.VmexProblem`: static resolution and solver controls plus a
differentiable parameter pytree. `problem.parameters_for(new_solution)` maps another
near-axis solution into that pytree, so gradients flow from the near-axis inputs through
the boundary map and the VMEX equilibrium. The solution needs the same `nfp` and
`sG * spsi`, and the same helicity if `qs_surfaces` are used with the default `helicity_n`.
Under a JAX transformation another helicity gives NaN. The quasisymmetry
helicity defaults to $(M, N) = (1, h)$, with $h$ = `geometry.frame_helicity`. The traceable
quasisymmetry profile requires stellarator symmetry (pass `qs_surfaces=()` for asymmetric
boundaries) and is off by default for quasi-isodynamic solutions.
`VmexRadialQuantities.iota` uses the NEARAX sign, while `iota_vmec` keeps VMEC's.
The interface was validated against VMEX commit `2a40d756`
(`problem.validated_commit`), and {doc}`../examples/14_vmex_radial_profiles` runs it.

## ESSOS

[ESSOS](https://github.com/uwplasma/ESSOS) uses NEARAX through two entry points.

**Near-axis field.** `nearax.near_axis.near_axis` is a thin mutable adapter over
{func}`~nearax.solve` for stellarator-symmetric axes. It preserves the pyQSC/ESSOS
constructor arguments (`rc, zs, etabar, B0, sigma0, I2, nphi, spsi, sG, nfp, order, B2c,
p2, B2s`) and exposes degrees of freedom `dofs`/`x` ordered `rc, zs, etabar` (setting them
re-solves). It also keeps the `(component, sample)` layouts of `B_axis`, `grad_B_axis`, and
`grad_grad_B_axis`, along with `get_boundary`, `to_vmec`, `plot`, `B_mag`, and `to_vtk`. Every
other attribute is delegated to the immutable `solution`. It requires odd `nphi`. New code
should use `solve` directly.

**Coil targets.** For finite-beta coil design, ESSOS takes the external field, gradient and
Hessian from {func}`~nearax.plasma_hessian_on_axis`:

```python
result = nax.plasma_hessian_on_axis(solution, formal_radius=0.15)
B_ext = result.field.external_field                   # (nphi, 3)
dB_ext = result.field.external_gradient_independent   # (nphi, 5)  xx, yy, xy, xz, yz
ddB_ext = result.external_hessian_independent         # (nphi, 7)  xxx ... yyz
```

NEARAX never imports ESSOS. ESSOS imports `near_axis`, `Qsc`, `solve`, `Axis`, the
plasma functions and STF packers of `nearax.plasma`, `to_vmec`, `vmec_boundary`,
`uniform_cylindrical_surface`, `geometry.compute_axis_geometry`, and `second_order.MU0`.
These module paths are kept stable, and the adapter's attributes and methods are checked by
`tests/unit/test_api.py` and `.github/workflows/compatibility.yml`.


## Command-line and TOML interface

The `nearax` command solves both quasisymmetric (`Qsc`) and quasi-isodynamic (`Qic`)
configurations from flat or sectioned TOML files and optional command-line overrides.
Flat top-level `Qsc` files (`nearax case.toml`) remain supported and print a compact JSON
summary to standard output.

Structured TOML decks support the sections `[equilibrium]`, `[axis]`, `[qi]`,
`[second_order]`, `[solver]`, `[optimize]`, `[diagnostics]`, `[field_jet]`, `[plasma]`,
`[vmec]`, `[vmex]`, and `[output]`. Unknown keys, duplicate keys across sections,
mismatched types, and colliding output paths (including overwriting the input TOML file)
are rejected before solving.

Any present action table (`[optimize]`, `[field_jet]`, `[plasma]`, `[vmec]`, `[vmex]`)
runs by default and can be turned off with `enabled = false`.

```toml
[equilibrium]
preset = "r2 section 5.3"
order = "r2"
nphi = 61

[optimize]

[diagnostics]
b20 = true
mercier = true
singularity = true
residuals = true
# For Qic r2/r3 cases, set qi_r2 = true for second-order QI diagnostics

[field_jet]

[vmec]
path = "input.case"
r = 0.03

[output]
json = "summary.json"
npz = "solution.npz"
pretty = true
```

When `[vmec]` or `[vmex]` is configured without an explicit `order`, second-order
solutions are automatically upgraded via `solve_third_order` so exported boundaries
include the third-order flux-surface correction. When both `[vmec]` and `[vmex]` are
enabled in the same run, they share one export order and radius `r`, and disagreeing
values are rejected before solving.

Run `nearax --list-presets` to print bundled paper presets, or override any TOML key from
the command line with repeatable `--set section.key=value` options (parsed as TOML, so
negative numbers such as `--set equilibrium.p2=-6e5` and arrays work directly):

```bash
nearax --preset "r2 section 5.1" --set equilibrium.p2=-6e5 --set diagnostics.mercier=true --to-vmec input.qa --r 0.02
```
