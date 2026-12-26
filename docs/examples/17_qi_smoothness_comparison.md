# Smoothness of six quasi-isodynamic parameterizations

Solves the one-period quasi-isodynamic axis of Jorge et al. (2022) with five choices of the
field-line label `omn_method`, and with a spline for the first-order amplitude in the last row.
{doc}`../user_guide/qi_smooth_methods` defines them.
Run `JAX_ENABLE_X64=1 python examples/17_qi_smoothness_comparison.py`; `--plot` also saves the
labels, $\sigma$ and its spectrum as a figure, and `--nphi` changes the grid.

At the default `nphi = 301` the script prints:

| method | $\iota$ | max elongation | min $L_{\nabla B}$ | trace error | $\sigma$ tail |
|---|---|---|---|---|---|
| `buffer` | -0.701447 | 6.3567 | 0.19273 | 4.77e-03 | 4.02e-06 |
| `non-zone` | -0.671771 | 5.2000 | 0.22276 | 5.67e-03 | 4.14e-06 |
| `non-zone-smoother` | -0.658004 | 5.1951 | 0.23403 | 6.03e-03 | 3.51e-06 |
| `non-zone-fourier` | -0.671416 | 5.2146 | 0.22489 | 5.71e-03 | 3.54e-06 |
| `simple-fourier` | -0.659415 | 5.2021 | 0.23470 | 6.05e-03 | 3.45e-06 |
| `spline` | -0.661301 | 4.8796 | 0.22900 | 6.26e-03 | 3.23e-06 |

The trace error is the largest trace of $\nabla\mathbf{B}$ on the axis over its largest entry. The
trace is $\nabla\cdot\mathbf{B}$, so it measures the error of the grid; it does not bound the error
of the full gradient. The $\sigma$ tail is the RMS of the upper half of its spectrum in cylindrical
$\phi$ over the peak. Neither separates the smooth labels from `buffer` here; the user guide relates
both to the shape of the axis. From `nphi = 151` to 451 the trace error falls from 5e-2–7e-2 to
about 2e-4 and the tail from 3e-5–4e-5 to 5e-7–8e-7. Over the same grids $\iota$ changes by less
than 5e-5 and the smallest $L_{\nabla B}$ by about 2 %.

The label does change the solution. `buffer` keeps the field omnigenous outside its buffers and
has the largest elongation and the smallest $L_{\nabla B}$ of the six.

```{literalinclude} ../../examples/17_qi_smoothness_comparison.py
:language: python
:caption: examples/17_qi_smoothness_comparison.py
```
