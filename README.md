# NEARAX

[![Tests](https://github.com/uwplasma/NEARAX/actions/workflows/tests.yml/badge.svg)](https://github.com/uwplasma/NEARAX/actions/workflows/tests.yml)
[![Coverage](https://codecov.io/gh/uwplasma/NEARAX/graph/badge.svg)](https://codecov.io/gh/uwplasma/NEARAX)
[![Docs](https://readthedocs.org/projects/nearax/badge/?version=latest)](https://nearax.readthedocs.io/en/latest/)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

NEARAX constructs quasisymmetric and quasi-isodynamic stellarator magnetic fields near the magnetic axis in JAX. It solves the Garren-Boozer near-axis equations through second order at finite pressure and current, adds the pyQSC-compatible third-order flux-constraint boundary correction, and builds smooth first-order quasi-isodynamic fields with varying on-axis field strength.

Solutions are immutable JAX pytrees. The nonlinear sigma solve and the dense second-order linear system are differentiated at their converged solutions through the implicit function theorem via [SOLVAX](https://github.com/uwplasma/SOLVAX), so gradients flow cleanly from axis shapes and scalar parameters to rotational transform, $B_{20}$ variation, singular radius, Mercier terms, external coil field targets, and fixed-boundary [VMEX](https://github.com/uwplasma/VMEX) equilibria.

![Quasi-axisymmetric, quasi-helical, and quasi-isodynamic near-axis stellarator surfaces colored by magnetic field strength](docs/_static/figures/overview.webp)

Near-axis flux surfaces built with NEARAX and colored by magnetic field strength $|B|$: toroidal contours for quasi-axisymmetry (`precise QA`, $n_{\mathrm{fp}}=2$, $r=0.15\ \mathrm{m}$), helical contours for quasi-helical symmetry (`2022 QH nfp4 well`, $n_{\mathrm{fp}}=4$, $r=0.12\ \mathrm{m}$), and poloidally closed contours for smooth quasi-isodynamicity ($n_{\mathrm{fp}}=1$, $r=0.08\ \mathrm{m}$).

## Capabilities at a glance

| Area | Scope |
| --- | --- |
| First-order QS | Periodic $\sigma$ Riccati equation for $\iota$, elliptical cross-sections, elongation, $\nabla\mathbf{B}$, and $L_{\nabla B}$ |
| Second-order QS | Complete finite-$p_2$, finite-$I_2$ system for $X_{20}$, $Y_{20}$, second harmonics, $B_{20}$, and $G_2$ |
| Third-order QS | pyQSC-compatible $O(r^3)$ flux-constraint boundary correction (`order="r3"`) |
| Smooth first-order QI | `Qic` with signed Frenet frames, iterative Boozer $\varphi$, six field-line label modes, and degree-7 amplitude splines |
| Diagnostics and jets | On-axis field, gradient, and Hessian (`total_field_jet`), singular radius $r_{\mathrm{sing}}$, Mercier terms, exact single-LU `optimize_B2c` |
| Plasma-coil split | Matched free-space plasma field, gradient, and Hessian, plus $3+5+7$ symmetric trace-free external coil targets |
| Differentiation | Compiled `jax.jit` solves, `jax.vmap` batching, SOLVAX implicit JVPs and VJPs with NaN guards on unconverged solves |
| Equilibrium and coils | Fixed-boundary VMEC `&INDATA` export (`to_vmec`), differentiable VMEX bridge (`to_vmex_problem`), and ESSOS adapter |

## Installation

Install from GitHub (requires Python 3.10 or newer, with Python 3.11+ recommended for JAX 0.8.2+):

```bash
python -m pip install git+https://github.com/uwplasma/NEARAX.git
```

This installs the solver, diagnostics, field-jet tools, VMEC exporter, and Matplotlib plotting helpers. Install [VMEX](https://github.com/uwplasma/VMEX) separately (`python -m pip install vmex`) when using the differentiable equilibrium bridge.

All calculations require 64-bit floating-point arithmetic. NEARAX does not modify JAX global settings on import, so enable `x64` before creating arrays:

```bash
export JAX_ENABLE_X64=1
```

Or enable it at the top of a Python script with `jax.config.update("jax_enable_x64", True)`.

## Quickstart

### Python API

NEARAX bundles 20 published quasisymmetric configurations via `Qsc.from_paper` alongside the general `solve` entry point. The snippet below solves section 5.1 of Landreman and Sengupta (2019) at second order and differentiates $B_{20}$ variation through both implicit solves:

```python
import jax
jax.config.update("jax_enable_x64", True)
import nearax as nax

solution = nax.Qsc.from_paper("r2 section 5.1", order="r2", nphi=61)
assert solution.root_report.converged and solution.linear_report.converged
print(f"iota = {float(solution.iota):.6f}")
print(f"B20 variation = {float(solution.B20_variation):.6f} T/m^2")
print(f"r_singularity = {float(solution.r_singularity):.6f} m")

# Implicit derivative through both the Newton sigma solve and the second-order linear solve
grad_b20 = jax.grad(
    lambda e: nax.solve(
        axis=solution.axis, etabar=e, B2c=-0.00322, order=2, nphi=61
    ).B20_variation
)(0.64)
print(f"d(B20 variation)/d(etabar) = {float(grad_b20):.6f}")
```

Verified output:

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

## Key capabilities

### Quasisymmetric construction and optimization

At second order, $B_{20}$ is affine in $B_{2c}$. `optimize_B2c` eliminates $B_{2c}$ analytically in a single LU factorization to minimize the weighted $B_{20}$ variance. On the section 5.1 axis above, `nax.optimize_B2c(solution)` sets $B_{2c} = -0.49173\ \mathrm{T/m^2}$ and reduces `B20_variation` from `0.3743` to `0.1405 T/m^2`. Combining `optimal_B2c_value` with `jax.jacfwd` and SciPy least squares refines axis shapes down to near-constant $B_{20}$ (see [`examples/06_optimize_axis_B20.py`](examples/06_optimize_axis_B20.py)).

<p align="center">
  <img src="docs/_static/figures/stellarator_rotation.webp" width="440"
       alt="Rotating four-period quasi-helically symmetric stellarator surface colored by magnetic field strength">
</p>

### Smooth quasi-isodynamic fields

`Qic` solves first-order stellarator-symmetric quasi-isodynamic equilibria with varying on-axis field strength $B_0(\varphi)$ and inflection points at the field extrema. It supports six field-line label modes (`"non-zone"`, `"buffer"`, `"non-zone-smoother"`, `"simple-fourier"`, `"non-zone-fourier"`, and differentiable `"fourier"` modes via `label_svals`), plus an even degree-7 periodic spline (`d_over_curvature_spline`) and empirical shaping (`k_second_order_SS`):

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
  <img src="docs/_static/figures/example_16.png" width="540"
       alt="Contours of magnetic field strength in Boozer angles for a first-order quasi-isodynamic stellarator">
</p>

For comparison, [example 16](examples/16_first_order_qi.py) shows the buffered (`omn_method="buffer"`, `nphi=151`) solution at `r = 0.02` m. The dotted lines mark the buffer edges and the dashed line follows one field line.

### On-axis field jets and plasma-coil separation

`total_field_jet` evaluates the on-axis magnetic field, gradient, and Hessian in regular coordinates. At finite pressure or current, `plasma_hessian_on_axis` computes the matched free-space plasma contribution and subtracts it from the total field jet to produce the symmetric trace-free $3+5+7$ external vacuum targets required by coils (used directly by [ESSOS](https://github.com/uwplasma/ESSOS)).

![Spectral convergence of rotational transform, B20, field-jet divergence, and regularized plasma axis integral](docs/_static/figures/convergence.png)

Spectral convergence with toroidal resolution $n_{\phi}$ per field period: (a) $\iota$ and $B_{20}$ against high-resolution reference on section 5.1, (b) divergence of the total field jet, and (c) fourth-order convergence of the regularized full-axis plasma-field integral with endpoint kink correction.

### VMEC and differentiable VMEX export

`vmec_boundary` maps the near-axis surface onto uniform cylindrical toroidal angles using a $C^2$ periodic cubic spline for quasisymmetric axes and trigonometric interpolation for shifted QI grids, returning a jittable, differentiable Fourier representation. `to_vmec` writes standard fixed-boundary `&INDATA` decks (with `MPOL = mpol + 1` and radius fold warnings). `to_vmex_problem` builds an in-memory [VMEX](https://github.com/uwplasma/VMEX) equilibrium problem so gradients propagate from near-axis inputs through the converged finite-radius equilibrium:

```python
export = nax.to_vmec(solution, "input.qa", r=0.05, mpol=8, ntor=10)
problem = nax.to_vmex_problem(solution, r=0.02, mpol=6, ntor=6, ns_array=(15, 31))
```

### Differentiation and performance

Both implicit solves are wrapped with SOLVAX custom JVP and VJP rules. One LU factorization serves both the primal second-order solve and its reverse-mode adjoint. If either solve fails to converge, tangents and cotangents are masked to NaN rather than returning inaccurate gradients.

Measured on an Apple Silicon CPU (`float64`, section 5.1 at `nphi=61`, `order=2`):

| Operation | Compile time | Warm median |
| --- | --- | --- |
| Second-order solve (`solve`) | 0.71 s | 2.6 ms |
| Reverse-mode gradient (`jax.grad`) | 1.62 s | 5.7 ms |

The implicit derivative `d(B20_variation)/d(etabar)` matches a centered finite difference (`eps = 1e-6`) to relative error `5.0e-8`. Independent parameter sweeps batch directly with `jax.vmap` over traced scalar or axis inputs (see [`examples/07_build_database.py`](examples/07_build_database.py)).

## Examples and documentation

Full documentation, governing equations, tutorials, and API reference are hosted at [nearax.readthedocs.io](https://nearax.readthedocs.io/en/latest/). Runnable scripts live in [`examples/`](examples/):

| Script | Topic |
| --- | --- |
| [`01_first_order_qa.py`](examples/01_first_order_qa.py), [`02_first_order_qh.py`](examples/02_first_order_qh.py) | First-order QA and QH solves |
| [`03_second_order_finite_beta.py`](examples/03_second_order_finite_beta.py) | Second-order finite-pressure equilibrium |
| [`05_optimal_B2c.py`](examples/05_optimal_B2c.py), [`06_optimize_axis_B20.py`](examples/06_optimize_axis_B20.py) | Exact $B_{2c}$ elimination and axis optimization |
| [`07_build_database.py`](examples/07_build_database.py) | Batched `jax.vmap` parameter scan with sensitivities |
| [`09_total_field_jet.py`](examples/09_total_field_jet.py), [`10_plasma_external_field_jet.py`](examples/10_plasma_external_field_jet.py) | Total, plasma, and external coil field jets |
| [`13_vmec_export.py`](examples/13_vmec_export.py), [`14_vmex_radial_profiles.py`](examples/14_vmex_radial_profiles.py) | VMEC export and differentiable VMEX profiles |
| [`16_first_order_qi.py`](examples/16_first_order_qi.py), [`17_qi_smoothness_comparison.py`](examples/17_qi_smoothness_comparison.py) | First-order QI and smooth label comparison |

Validation benchmarks and resolved-volume Biot-Savart studies live in [plasma-coil-fields](https://github.com/rogeriojorge/plasma-coil-fields/tree/pyqsc-jax-validation/pyqsc_jax_validation).

## Credits and license

NEARAX follows the near-axis conventions of [pyQSC](https://github.com/landreman/pyQSC) by Matt Landreman, relies on [SOLVAX](https://github.com/uwplasma/SOLVAX) for implicit differentiation, and integrates with [VMEX](https://github.com/uwplasma/VMEX) and [ESSOS](https://github.com/uwplasma/ESSOS). Released under the MIT license (see [`LICENSE`](LICENSE) for third-party notices).
