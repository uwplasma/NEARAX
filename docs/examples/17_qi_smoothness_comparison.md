# Smoothness of six quasi-isodynamic parameterizations

Solves the one-period quasi-isodynamic axis of {cite:t}`jorge2022single` with five choices of
the field-line label `omn_method`, plus a degree-7 spline for the first-order amplitude in the
last row ({doc}`../user_guide/qi_smooth_methods`). Run
`python examples/17_qi_smoothness_comparison.py`.

```{figure} ../_static/figures/example_17.png
:width: 90%
:alt: Comparison of six QI field-line label and amplitude parameterizations on a one-period axis

Departure from omnigenity $a(\varphi)-y$, window factor $w = 1 - da/d\varphi$, first-order
$\sigma(\varphi)$, and normalized cylindrical-$\phi$ spectrum for all six parameterizations
at `nphi = 301`.
```

At the default `nphi = 301` the script prints:

| method | $\iota$ | max elongation | min $L_{\nabla B}$ | trace error | $\sigma$ tail | $w$, lower half | $w$, $\lvert y\rvert<0.8\pi$ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `buffer` | -0.701447 | 6.3567 | 0.19273 | 4.77e-03 | 4.02e-06 | 0.0000 | 0.0014 |
| `non-zone` | -0.671771 | 5.2000 | 0.22276 | 5.67e-03 | 4.14e-06 | 0.1059 | 1.7902 |
| `non-zone-smoother` | -0.658004 | 5.1951 | 0.23403 | 6.03e-03 | 3.51e-06 | 0.2069 | 2.2511 |
| `non-zone-fourier` | -0.671416 | 5.2146 | 0.22489 | 5.71e-03 | 3.54e-06 | 0.2442 | 1.8005 |
| `simple-fourier` | -0.659415 | 5.2021 | 0.23470 | 6.05e-03 | 3.45e-06 | 0.1217 | 2.4188 |
| `spline` | -0.661301 | 4.8796 | 0.22900 | 6.26e-03 | 3.23e-06 | 0.1217 | 2.4188 |

The trace error is the largest trace of $\nabla\mathbf{B}$ on the axis divided by its largest
entry. Since the trace is $\nabla\cdot\mathbf{B}$, it measures discretization error on the grid
without bounding the error of the full gradient. The $\sigma$ tail is the RMS of the upper half
of its spectrum in cylindrical $\phi$ normalized by the peak. Neither metric separates the smooth
labels from `buffer` on this axis, as explained in {doc}`../user_guide/qi_smooth_methods`. From
`nphi = 151` to `451` the trace error falls from `5e-2`–`7e-2` to about `2e-4` and the tail from
`3e-5`–`4e-5` to `5e-7`–`8e-7`. Over the same grids $\iota$ changes by less than `5e-5` and the
smallest $L_{\nabla B}$ by about 2 %.

The last two columns are the largest $\lvert w\rvert$ where $B_0$ is below its mean and outside the
zones of `buffer`. The `buffer` value shown as 0.0000 is $2.46\times10^{-5}$. Exact omnigenity is $w = 0$. The guide says when to use each method.

The label does change the solution. `buffer` keeps the field omnigenous outside its buffers and
has the largest elongation and the smallest $L_{\nabla B}$ of the six.

```{literalinclude} ../../examples/17_qi_smoothness_comparison.py
:language: python
:caption: examples/17_qi_smoothness_comparison.py
```
