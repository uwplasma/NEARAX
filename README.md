# NEARAX

[![Tests](https://github.com/uwplasma/NEARAX/actions/workflows/tests.yml/badge.svg)](https://github.com/uwplasma/NEARAX/actions/workflows/tests.yml)
[![Coverage](https://codecov.io/gh/uwplasma/NEARAX/graph/badge.svg)](https://codecov.io/gh/uwplasma/NEARAX)
[![Docs](https://readthedocs.org/projects/nearax/badge/?version=latest)](https://nearax.readthedocs.io/en/latest/)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://github.com/uwplasma/NEARAX/blob/main/pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/uwplasma/NEARAX/blob/main/LICENSE)

NEARAX constructs quasisymmetric and quasi-isodynamic stellarator equilibria near the magnetic axis in JAX. Solutions are immutable JAX pytrees. NEARAX uses [SOLVAX](https://github.com/uwplasma/SOLVAX) for implicit differentiation of the first-order solve and second-order dense linear systems.

![Quasi-axisymmetric, quasi-helical, and quasi-isodynamic near-axis stellarator surfaces colored by magnetic field strength](https://raw.githubusercontent.com/uwplasma/NEARAX/main/docs/_static/figures/overview.webp)

Near-axis flux surfaces colored by magnetic field strength $|B|$: toroidal contours for quasi-axisymmetry (`precise QA`, $n_{\mathrm{fp}}=2$, $r=0.15\ \mathrm{m}$), helical contours for quasi-helical symmetry (`2022 QH nfp4 well`, $n_{\mathrm{fp}}=4$, $r=0.12\ \mathrm{m}$), and poloidally closed contours for smooth quasi-isodynamicity ($n_{\mathrm{fp}}=1$, $r=0.08\ \mathrm{m}$).

## Capabilities at a glance

| Area | Scope |
| --- | --- |
| First-order QS | Periodic $\sigma$ Riccati solve for $\iota$, elliptical cross-sections, elongation, $\nabla\mathbf{B}$, and $L_{\nabla B}$ |
| Second-order QS | Finite-$p_2$, finite-$I_2$ system for $X_{20}$, $Y_{20}$, second harmonics, $B_{20}$, and $G_2$ |
| Third-order QS | pyQSC-compatible $O(r^3)$ flux-constraint boundary correction (`order="r3"`) |
| Smooth QI (`r1`, `r2`, `r3`) | `Qic` with signed Frenet frames, iterative Boozer $\varphi$, smooth field-line labels, finite $p_2$/$I_2$, and $O(r^3)$ flux consistency |
| Diagnostics and jets | On-axis field, gradient, and Hessian (`total_field_jet`), singular radius $r_{\mathrm{sing}}$, Mercier terms, exact `optimize_B2c` |
| Plasma-coil separation | Matched free-space plasma field, gradient, and Hessian subtracted to give vacuum coil targets |
| Differentiation | Compiled `jax.jit` solves, `jax.vmap` batching, and SOLVAX implicit JVPs and VJPs with NaN guards |
| Equilibrium and coils | Fixed-boundary VMEC `&INDATA` export (`to_vmec`), near-axis fit of a VMEC equilibrium (`from_vmec`), differentiable VMEX bridge (`to_vmex_problem`), and ESSOS adapter |

## Installation

Install from PyPI (Python 3.10 or newer, Python 3.11+ recommended for JAX 0.8.2+):

```bash
python -m pip install nearax
```

To install the latest development version from source, run `python -m pip install git+https://github.com/uwplasma/NEARAX.git`.

This installs the solver, diagnostics, field-jet tools, VMEC exporter, and Matplotlib plotting helpers. Install [VMEX](https://github.com/uwplasma/VMEX) separately (`python -m pip install vmex`) for the differentiable equilibrium bridge.

Enable 64-bit JAX arithmetic before creating arrays (NEARAX does not mutate global JAX settings on import):

```bash
export JAX_ENABLE_X64=1
```

Or call `jax.config.update("jax_enable_x64", True)` at the top of a script.

## Quickstart

### Python API

NEARAX bundles 20 published quasisymmetric presets via `Qsc.from_paper` alongside the general `solve` entry point. The snippet below solves section 5.1 of Landreman and Sengupta (2019) at second order and differentiates $B_{20}$ variation through both implicit solves:

```python
import jax
jax.config.update("jax_enable_x64", True)
import nearax as nax

solution = nax.Qsc.from_paper("r2 section 5.1", order="r2", nphi=61)
assert solution.root_report.converged and solution.linear_report.converged
print(f"iota = {float(solution.iota):.6f}")
print(f"B20 variation = {float(solution.B20_variation):.6f} T/m^2")
print(f"r_singularity = {float(solution.r_singularity):.6f} m")

grad_b20 = jax.grad(
    lambda e: nax.solve(
        axis=solution.axis, etabar=e, B2c=-0.00322, order=2, nphi=61
    ).B20_variation
)(0.64)
print(f"d(B20 variation)/d(etabar) = {float(grad_b20):.6f}")
```

Output:

```text
iota = -0.420473
B20 variation = 0.374326 T/m^2
r_singularity = 0.225790 m
d(B20 variation)/d(etabar) = -3.268225
```

### Command line

Save top-level `Qsc` inputs as `case.toml` and run `nearax case.toml`. The command enables 64-bit mode and prints a JSON summary with rotational transform, axis length, maximum elongation, residuals, and second- or third-order diagnostics.

```toml
rc = [1.0, 0.155, 0.0102]
zs = [0.0, 0.154, 0.0111]
nfp = 2
etabar = 0.64
B2c = -0.00322
order = "r2"
nphi = 61
```

```bash
nearax case.toml
```

## Highlights

### Second-order quasisymmetry and exact $B_{2c}$ optimization

Second-order solutions solve the finite-pressure, finite-current Garren-Boozer system and check both $B_{20}(\varphi)$ uniformity and the flux-surface singularity radius $r_{\mathrm{sing}}$. Because the second-order operator is linear in $B_{2c}$, `optimize_B2c` finds the exact $B_{2c}$ minimizing the $B_{20}$ variance in one linear factorization without an outer loop:

```python
opt = nax.optimize_B2c(solution)
print(f"optimal B2c = {float(opt.B2c_optimal):.5f}, B20 variation = {float(opt.solution.B20_variation):.4f} T/m^2")
# optimal B2c = -0.49173, B20 variation = 0.1405 T/m^2
```

<p align="center">
  <img src="https://raw.githubusercontent.com/uwplasma/NEARAX/main/docs/_static/figures/stellarator_rotation.webp" width="380"
       alt="Rotating 3D view of the 2022 QH nfp4 well near-axis stellarator colored by magnetic field strength">
</p>

### Smooth quasi-isodynamic fields

`Qic` constructs quasi-isodynamic fields (`order="r1"`, `"r2"`, or `"r3"`) around axes with vanishing curvature at the field-strength extrema, using signed Frenet frames and smooth field-line label maps (see the [smooth QI guide](https://nearax.readthedocs.io/en/latest/user_guide/qi_smooth_methods.html) for label modes and spline options):

```python
qi = nax.Qic(
    rc=[1.0, 0.0, -0.2],
    zs=[0.0, 0.0, 0.35],
    nfp=1,
    B0_vals=[1.0, 0.1],
    d_svals=[0.0, 1.08, 0.26, 0.46],
    omn_method="simple-fourier",
    k_buffer=5,
    nphi=181,
)
print(f"iota = {float(qi.iota):.4f}, max elongation = {float(qi.elongation.max()):.2f}")
# iota = 0.5882, max elongation = 5.10
```

<p align="center">
  <img src="https://raw.githubusercontent.com/uwplasma/NEARAX/main/docs/_static/figures/example_16.png" width="540"
       alt="Contours of magnetic field strength in Boozer angles for a first-order quasi-isodynamic stellarator">
</p>

For comparison, [example 16](https://github.com/uwplasma/NEARAX/blob/main/examples/16_first_order_qi.py) shows the buffered (`omn_method="buffer"`, `nphi=151`) solution at `r = 0.02` m. The dotted lines mark the buffer edges and the dashed line follows one field line.

### Splines and second-order quasi-isodynamic fields

`Qic` takes each profile as Fourier modes or as degree-seven splines through a few values between the field maximum and minimum. With `qi_X2_knots` it also fits the second-order shaping, so that the field is approximately quasi-isodynamic at second order (residual `B2c_qi_deviation_max`), with or without pressure:

```python
qi2 = nax.Qic(
    rc=[1.0, 0.0, -0.37537291, 0.0, 0.06404308, 0.0, -0.00572616],
    zs=[0.0, 0.0, -0.25548563, 0.0, 0.05035951, 0.0, -0.00445664],
    B0_spline=[1.16, 1.113137, 1.0, 0.886863, 0.84],
    d_over_curvature_spline=[0.594653, 0.5609, 0.580037, 0.580613, 0.579437],
    omn_method="non-zone-fourier",
    inflection_modes=(6, 1),
    qi_X2_knots=24,
    p2=-2.5e5,
    order="r3",
    nphi=101,
)
print(f"iota = {float(qi2.iota):.4f}, r_singularity = {float(qi2.r_singularity):.4f} m")
# iota = -0.5903, r_singularity = 0.0783 m
```

In the one-period vacuum example, this shaping lowers the estimated singular radius from 0.7989 to 0.0762 m ([guide](https://nearax.readthedocs.io/en/latest/user_guide/qi_smooth_methods.html#second-order-qi-condition-and-turning-point-regularity)).

| Field | Call | First order | Second order | Examples |
| --- | --- | --- | --- | --- |
| QA, QH | `Qsc` | `etabar`, the axis sets QA or QH | `B2c`, `p2` | 01, 02, 03 |
| QI, Fourier | `Qic` | `B0_vals`, `d_over_curvature` | `X2c_vals`, `X2s_vals`, `p2` | 17, 18 |
| QI, splines | `Qic` | `B0_spline`, `d_over_curvature_spline` | `qi_X2_knots` or `X2c_spline`, `X2s_spline`, `p2` | 17, 18, 19 |

The same names work in a TOML file. `order` is `"r1"`, `"r2"` or `"r3"`, and `omn_method` chooses the field-line label. The [guide](https://nearax.readthedocs.io/en/latest/user_guide/qi_smooth_methods.html) has a table of the methods and when to use each.

<p align="center">
  <img src="https://raw.githubusercontent.com/uwplasma/NEARAX/main/docs/_static/figures/example_17.png" width="640"
       alt="Omnigenity departure, window factor, sigma and its spectrum for five QI labels and a spline amplitude">
</p>

### On-axis field jets and plasma-coil separation

`total_field_jet` evaluates the on-axis magnetic field, gradient, and Hessian in regular coordinates. At finite pressure or current, `plasma_hessian_on_axis` subtracts the matched free-space plasma contribution to produce the vacuum external coil targets used by [ESSOS](https://github.com/uwplasma/ESSOS).

![Spectral convergence of rotational transform, B20, field-jet divergence, and regularized plasma axis integral](https://raw.githubusercontent.com/uwplasma/NEARAX/main/docs/_static/figures/convergence.png)

On section 5.1 at $n_\phi = 61$ versus 361, $\iota$ agrees to $1.2 \times 10^{-15}$ and scaled $B_{20}[0]$ to $1.0 \times 10^{-9}$, while panel (c) shows fourth-order convergence of the regularized plasma-field integral on DB52521.

### VMEC and differentiable VMEX export

`vmec_boundary` returns a jittable, differentiable Fourier boundary on uniform cylindrical angles, `to_vmec` writes standard fixed-boundary `&INDATA` files, and `to_vmex_problem` builds an in-memory [VMEX](https://github.com/uwplasma/VMEX) problem for end-to-end optimization (use `order="r3"` for $O(r^3)$ flux-surface consistency at finite radius):

```python
solution_r3 = nax.Qsc.from_paper("r2 section 5.1", order="r3", nphi=61)
export = nax.to_vmec(solution_r3, "input.qa", r=0.05, mpol=8, ntor=10)
problem = nax.to_vmex_problem(solution_r3, r=0.02, mpol=6, ntor=6, ns_array=(15, 31))
```

### Differentiation and performance

Both implicit solves use SOLVAX custom JVP and VJP rules, reusing one LU factorization for the primal second-order solve and its adjoint and masking tangents to NaN if either solve fails to converge.

From [`docs/_static/figures/measurements.json`](https://github.com/uwplasma/NEARAX/blob/main/docs/_static/figures/measurements.json) (Apple arm64 CPU, `float64`, section 5.1 at `nphi=61`, `order=2`, matching the [differentiation guide](https://nearax.readthedocs.io/en/latest/user_guide/differentiation.html)):

| Operation | First call incl. compilation | Warm median |
| --- | --- | --- |
| Second-order solve (`solve`) | 0.6 s | 0.95 ms |
| Jitted grad of $B_{20}$ variation (`jax.grad`) | 0.8 s | 0.56 ms |

With step `eps = 1e-5` at `nphi = 61`, the implicit derivative `d(B20_variation)/d(etabar)` matches a centered finite difference to relative error `7.1e-09` (see `docs/scripts/measurements.py`). Independent parameter sweeps batch directly with `jax.vmap` (see [`examples/07_build_database.py`](https://github.com/uwplasma/NEARAX/blob/main/examples/07_build_database.py)).

## Examples and documentation

Full documentation, governing equations, tutorials, and API reference are hosted at [nearax.readthedocs.io](https://nearax.readthedocs.io/en/latest/). Runnable scripts live in [`examples/`](https://github.com/uwplasma/NEARAX/tree/main/examples):

| Script | Topic |
| --- | --- |
| [`01_first_order_qa.py`](https://github.com/uwplasma/NEARAX/blob/main/examples/01_first_order_qa.py), [`02_first_order_qh.py`](https://github.com/uwplasma/NEARAX/blob/main/examples/02_first_order_qh.py) | First-order QA and QH solves |
| [`03_second_order_finite_beta.py`](https://github.com/uwplasma/NEARAX/blob/main/examples/03_second_order_finite_beta.py) | Second-order finite-pressure equilibrium |
| [`05_optimal_B2c.py`](https://github.com/uwplasma/NEARAX/blob/main/examples/05_optimal_B2c.py), [`06_optimize_axis_B20.py`](https://github.com/uwplasma/NEARAX/blob/main/examples/06_optimize_axis_B20.py) | Exact $B_{2c}$ elimination and axis optimization |
| [`07_build_database.py`](https://github.com/uwplasma/NEARAX/blob/main/examples/07_build_database.py) | Batched `jax.vmap` parameter scan with sensitivities |
| [`09_total_field_jet.py`](https://github.com/uwplasma/NEARAX/blob/main/examples/09_total_field_jet.py), [`10_plasma_external_field_jet.py`](https://github.com/uwplasma/NEARAX/blob/main/examples/10_plasma_external_field_jet.py) | Total, plasma, and external coil field jets |
| [`13_vmec_export.py`](https://github.com/uwplasma/NEARAX/blob/main/examples/13_vmec_export.py), [`14_vmex_radial_profiles.py`](https://github.com/uwplasma/NEARAX/blob/main/examples/14_vmex_radial_profiles.py) | VMEC export and differentiable VMEX profiles |
| [`16_first_order_qi.py`](https://github.com/uwplasma/NEARAX/blob/main/examples/16_first_order_qi.py), [`17_qi_smoothness_comparison.py`](https://github.com/uwplasma/NEARAX/blob/main/examples/17_qi_smoothness_comparison.py) | First-order QI and smooth label comparison |
| [`18_second_order_qi_splines.py`](https://github.com/uwplasma/NEARAX/blob/main/examples/18_second_order_qi_splines.py), [`19_finite_beta_qi_r2_r3.py`](https://github.com/uwplasma/NEARAX/blob/main/examples/19_finite_beta_qi_r2_r3.py) | Second-order QI from splines, in vacuum and at finite pressure (with TOML files) |
| [`20_qi_seed_search.py`](https://github.com/uwplasma/NEARAX/blob/main/examples/20_qi_seed_search.py) | Search for a practical QI field at 1 % beta (with a finished design as TOML file) |

Validation benchmarks and resolved-volume Biot-Savart studies live in [plasma-coil-fields](https://github.com/rogeriojorge/plasma-coil-fields/tree/pyqsc-jax-validation/pyqsc_jax_validation).

## Credits and license

NEARAX follows the near-axis conventions of [pyQSC](https://github.com/landreman/pyQSC) by Matt Landreman, relies on [SOLVAX](https://github.com/uwplasma/SOLVAX) for implicit differentiation, and integrates with [VMEX](https://github.com/uwplasma/VMEX) and [ESSOS](https://github.com/uwplasma/ESSOS). Released under the MIT license (see [`LICENSE`](https://github.com/uwplasma/NEARAX/blob/main/LICENSE) for third-party notices).
