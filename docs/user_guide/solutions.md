# Solutions and parameters

## Inputs

{func}`nearax.solve` takes an {class}`~nearax.Axis` and keyword scalars,
and {func}`nearax.Qsc` accepts the classic positional order
`rc, zs, rs, zc, nfp, etabar, sigma0, B0, I2, sG, spsi, nphi, B2s, B2c, p2, order`.
The JAX options `root_options` and `diagnostics` are keyword-only.

The package includes 20 input sets from [pyQSC](https://github.com/landreman/pyQSC/blob/cd75359ea47548d5db7ccb458c100085c04ba1bc/qsc/configurations.py).
For example, `Qsc.from_paper("precise QA", nphi=31)` overrides the grid size
without importing pyQSC. Integers 1–5 and strings `"5.1"` through `"5.5"` select
the corresponding second-order examples, which default to `order="r3"`. Keep the name static when tracing. The returned solution exposes
the input coefficients directly, `order` as a string, `R0p` and `Z0p` in cylindrical
angle, the differentiation matrices, `d_l_d_varphi`, `inv_L_grad_B` and `lasym`.

| argument | default | meaning | kind |
|---|---|---|---|
| `axis` / `rc, rs, zc, zs, nfp` | | axis Fourier series (m) | coefficients traced, `nfp` static |
| `etabar` | required by `solve`, 1 for `Qsc` | first-order field strength $\bar\eta$ (1/m) | traced |
| `B0` | 1 | on-axis field (T) | traced |
| `sigma0` | 0 | $\sigma(0)$ | traced |
| `I2` | 0 | current coefficient (T/m) | traced |
| `p2` | 0 | pressure coefficient (Pa/m²) | traced |
| `B2c`, `B2s` | 0 | second-order field harmonics (T/m²) | traced |
| `nphi` | 61 | grid points per field period | static |
| `order` | 1 | `1`/`"r1"`, `2`/`"r2"`, `3`/`"r3"` | static |
| `sG`, `spsi` | 1 | signs of $G_0$ and of the flux | static |
| `root_options` | defaults | {class}`~nearax.RootSolveOptions` | static |
| `diagnostics` | `False` | store diagnostics in the result | static |

Traced inputs are converted to float arrays, so a new value reuses the compiled function.
A new value of a static argument, a different `nfp` or a different number of axis modes
compiles a new one ({doc}`differentiation`). `solve` validates its inputs eagerly and
raises `ValueError`/`TypeError` for bad shapes, signs or orders.

## Quasi-isodynamic inputs (`Qic`)

{func}`nearax.Qic` constructs stellarator-symmetric quasi-isodynamic fields at `order="r1"`,
`"r2"`, or `"r3"` with varying $B_0(\varphi)$ and returns a {class}`~nearax.NearAxisSolution`
whose `inputs` is a {class}`~nearax.QiInputs` and whose `qi` field holds a
{class}`~nearax.QiFirstOrder` (`B0`, `d`, `d_bar`, `alpha`, `window`).

| argument | default | meaning |
| --- | --- | --- |
| `rc`, `zs` | required | stellarator-symmetric axis Fourier series [m] |
| `nfp` | `1` | number of field periods |
| `B0_vals` | required | cosine harmonics of $B_0(\varphi)$ [T] |
| `d_over_curvature` | `0.0` | scalar or cosine harmonics of $\bar d = d/\kappa$ |
| `d_over_curvature_spline` | `()` | knots for the even degree-7 periodic spline $S(\varphi)$ |
| `d_svals` | `(0.0,)` | sine harmonics of $d(\varphi)$ [1/m] |
| `k_second_order_SS` | `0.0` | empirical $B_0'/B_0$ shaping coefficient |
| `omn_method` | `"non-zone"` | field-line label mode ({doc}`qi_smooth_methods`) |
| `k_buffer`, `p_buffer` | `1`, `2` | polynomial or Fourier label orders |
| `label_svals` | `None` | differentiable sine modes for `omn_method="fourier"` |
| `delta` | `None` (`0.2 * pi / nfp`) | buffer width in Boozer angle (for `omn_method="buffer"`) |
| `sigma0` | `0.0` | $\sigma(0)$ |
| `I2` | `0.0` | current coefficient [T/m] |
| `p2` | `0.0` | quadratic pressure coefficient [Pa/m²] (used for `order >= 2`) |
| `X2c_vals` | `(0.0,)` | sine harmonics of odd $X_{2c}(\varphi)$ [1/m]; entry 0 is unused (`order >= 2`) |
| `X2s_vals` | `(0.0,)` | scalar or cosine harmonics of even $X_{2s}(\varphi)$ [1/m] (`order >= 2`) |
| `B0_spline`, `X2c_spline`, `X2s_spline` | `None` | spline values that replace `B0_vals`, `X2c_vals`, `X2s_vals` |
| `qi_X2_knots` | `None` | fit $X_2$ to the second-order QI condition on this many spline knots |
| `order` | `"r1"` | `1`/`"r1"`, `2`/`"r2"`, or `3`/`"r3"` |
| `sG`, `spsi` | `1`, `1` | signs of $G_0$ and of the toroidal flux |
| `nphi` | `151` | grid points per field period (odd) |
| `inflection_modes` | `(2, 1)` | even/odd axis modes enforcing zero curvature at extrema |
| `diagnostics` | `False` | precompute and attach `field_jet`, `singularity`, and exact condition numbers |
| `root_options` | defaults | {class}`~nearax.RootSolveOptions` |

## The solution object

The result is an immutable {class}`~nearax.NearAxisSolution`, a JAX pytree that can be
returned from `jax.jit` and batched with `jax.vmap`. To change an input, solve again.

| group | attributes |
|---|---|
| inputs and geometry | `inputs` ({class}`~nearax.NearAxisInputs`), `geometry` (Frenet frame, `curvature`, `torsion`, `varphi`, `d_d_varphi`, `abs_G0_over_B0`, `diagnostics`), shortcuts `axis`, `phi`, `varphi`, `R0`, `Z0`, `curvature`, `torsion`, `axis_length` |
| first order | `root_report`, `sigma`, `iota`, `iotaN`, `helicity`, `G0`, `X1s`, `X1c`, `Y1s`, `Y1c` and `*_untwisted`, `elongation`, `mean_elongation`, `B_axis`, `grad_B_axis` (and `*_cylindrical`), `L_grad_B` |
| second order | `second_order` ({class}`~nearax.SecondOrderData`): `linear_report`, `beta_1_report` (QI), `X20` ... `Z2c`, `beta_0`, `beta_1c`, `beta_1s`, `G2`, `B20`, `B2c`, `B2s`, `B20_mean`, `B20_anomaly`, `B20_residual`, `B20_variation`, derivatives and untwisted forms |
| third order | `third_order` ({class}`~nearax.ThirdOrderData`): `X3s1`, `X3c1`, `Y3s1`, `Y3c1`, ..., `flux_constraint_residual`, `consistency_error` |
| diagnostics | `r_singularity` (and `*_vs_varphi`), `grad_grad_B_axis`, `L_grad_grad_B`, `DMerc_times_r2`, `DWell_times_r2`, `DGeod_times_r2`, `d2_volume_d_psi2` |

Second- and third-order coefficients can be read directly from the solution
(`solution.X20` is `solution.second_order.X20`). Asking a first-order solution for a
second-order name raises `AttributeError`, so nothing is returned stale or half-initialized.

## Checking a result

`solve` and `Qsc` never raise on numerical failure ({func}`~nearax.Qic` does, see
{doc}`../theory/first_order`). Check

```python
assert solution.root_report.converged                 # sigma equation
assert solution.geometry.diagnostics.frenet_valid     # nonzero curvature everywhere
assert solution.linear_report.converged               # order >= 2
assert solution.linear_report.well_conditioned        # condition estimate <= 1e12
```

and, for anything that depends on the grid, solve again with twice the `nphi` and
compare. $B_{20}$, the Hessian, and the plasma field need more points than $\iota$. The
{doc}`../theory/second_order` figure shows typical rates. `root_report` and
`linear_report` hold residuals, iteration counts and condition estimates.

## Solver options

```python
options = nax.RootSolveOptions(atol=1e-12, rtol=1e-12, max_steps=40)
solution = nax.solve(axis=axis, etabar=-0.9, root_options=options)
```

`exact_condition_number=True` adds the SVD condition number of the final Jacobian to the
report.
