---
html_theme.sidebar_secondary.remove: true
---

# NEARAX

<p class="lead" style="text-align:center; max-width: 46rem; margin: 1rem auto;">
Differentiable near-axis construction of quasisymmetric and quasi-isodynamic stellarators in JAX,
with the on-axis field jet and its separation into a plasma part and an external coil target.
</p>

```{figure} _static/figures/overview.webp
:width: 100%
:alt: Quasi-axisymmetric, quasi-helical, and quasi-isodynamic near-axis stellarator surfaces colored by magnetic field strength

Near-axis flux surfaces colored by $|B|$: quasi-axisymmetric (`precise QA`, $n_\mathrm{fp}=2$,
$r=0.15$ m), quasi-helical (`2022 QH nfp4 well`, $n_\mathrm{fp}=4$, $r=0.12$ m), and smooth
quasi-isodynamic ($n_\mathrm{fp}=1$, $r=0.08$ m).
```

::::{grid} 1 2 3 3
:gutter: 3

:::{grid-item-card} Getting started
:link: getting_started/index
:link-type: doc
Install with 64-bit JAX and run your first QS and QI solves.
:::

:::{grid-item-card} Theory
:link: theory/index
:link-type: doc
Conventions, first-, second-, and third-order equations, smooth QI labels, the field jet,
the plasma field, and VMEC export.
:::

:::{grid-item-card} User guide
:link: user_guide/index
:link-type: doc
Solutions and inputs, smooth QI methods, lazy diagnostics, plotting, implicit derivatives,
VMEX, and ESSOS.
:::

:::{grid-item-card} Examples
:link: examples/index
:link-type: doc
One page per script in `examples/`, each with its figure and output.
:::

:::{grid-item-card} API reference
:link: api
:link-type: doc
The public names exported by `nearax`.
:::

:::{grid-item-card} Development
:link: development/index
:link-type: doc
Tests, validation benchmarks, and contributor guidelines.
:::
::::

## What the code does

Given a closed magnetic axis and a few scalar or harmonic inputs, NEARAX constructs near-axis
stellarator fields. It solves the Garren-Boozer equations for quasisymmetric configurations
{cite}`garren1991magnetic,landreman2019numerical,landreman2019highorder`, and the first-,
second-, and third-order quasi-isodynamic system with varying $B_0(\varphi)$
{cite}`plunk2019direct,camachomata2022direct,rodriguez2025near`.

| capability | scope |
| --- | --- |
| first-order QS ($r$) | periodic $\sigma$ equation for $\iota$, elliptical cross-sections, elongation, and $\nabla\mathbf B$ |
| second-order QS ($r^2$) | complete finite-pressure, finite-current system for $X_{20}, Y_{20}$, second harmonics, $B_{20}$, and $G_2$ |
| third-order QS ($r^3$) | pyQSC-compatible flux-constraint boundary correction |
| smooth QI ($r$, $r^2$, $r^3$) | signed Frenet frame, iterative Boozer $\varphi$, six field-line label modes, degree-7 amplitude splines, finite-$p_2$/$I_2$ second order, and varying-$B_0$ $O(r^3)$ flux consistency |
| diagnostics | on-axis field, gradient, and Hessian (`total_field_jet`) and singular radius for QS and QI; Mercier terms and exact single-LU `optimize_B2c` for QS |
| plasma field (QS) | matched free-space plasma field, gradient, and Hessian, plus the external vacuum target ($3+5+7$) |
| export | VMEC `&INDATA` file and in-memory, differentiable VMEX problem |

* Every solution is an immutable JAX pytree. `solve` is compiled with `jax.jit`, and a new
  value of a scalar input does not recompile it.
* The nonlinear and linear solves are differentiated through the implicit-function theorem
  at the converged solution. A failed solve returns NaN derivatives, never a wrong one
  (`Qic` raises `ValueError` outside JAX transforms and returns NaN inside them).
* All computations require 64-bit floats.

## Quick look

```python
import jax
jax.config.update("jax_enable_x64", True)
import nearax as nax

solution = nax.Qsc.from_paper("r2 section 5.1", order="r2", nphi=61)
print(solution.iota, solution.B20_variation, solution.r_singularity)

# Derivative of the B20 variation with respect to etabar, through both implicit solves
axis = solution.axis
d = jax.grad(lambda e: nax.solve(axis=axis, etabar=e, B2c=-0.00322,
                                 order=2, nphi=61).B20_variation)(0.64)
```

This is section 5.1 of {cite:t}`landreman2019highorder`: $\iota =$ {{ ls51_iota }},
$\max B_{20} - \min B_{20} =$ {{ ls51_B20_variation }} T/m², $r_\mathrm{sing} =$ {{ ls51_r_singularity }} m.

```{toctree}
:hidden:
:maxdepth: 2

getting_started/index
theory/index
user_guide/index
examples/index
api
development/index
```
