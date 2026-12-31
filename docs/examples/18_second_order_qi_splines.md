# Second-order quasi-isodynamic fields from splines

Gives $B_0$ and $d/\kappa$ by five spline values each and lets `qi_X2_knots` compute the
second-order shaping $X_2$ ({doc}`../user_guide/qi_smooth_methods`). The shaped field is
approximately quasi-isodynamic at second order, with the deviation below as residual. The last two
cases prescribe $X_2$ independently of the second-order condition. Run
`python examples/18_second_order_qi_splines.py`, or the first shaped case with 24 knots from
`nearax examples/18_second_order_qi_splines.toml --pretty`.

```{figure} ../_static/figures/example_18.png
:width: 100%
:alt: Field strength in Boozer angles for one, two and three field periods in vacuum.

Field strength at $r = 0.0125$ m, with one field line (dashed).
```

| case | $\iota$ | $r_\mathrm{sing}$ [m] | deviation | second-order residual |
| --- | --- | --- | --- | --- |
| one period, $X_2 = 0$ | -0.59028 | 0.7989 | 2.5687 | 5.6e-14 |
| one period, 8 knots | -0.59028 | 0.0945 | 0.6294 | 7.9e-13 |
| one period, 16 knots | -0.59028 | 0.0837 | 0.3911 | 1.0e-12 |
| one period, 24 knots | -0.59028 | 0.0762 | 0.1263 | 9.2e-13 |
| two periods, prescribed $X_2$ | -1.18350 | 0.4119 | 2.9678 | 7.3e-13 |
| three periods, prescribed $X_2$ | -1.59036 | 0.2303 | 10.7138 | 6.9e-12 |

The deviation is the largest difference between $B_{2c}^\mathrm{QI}$ and its omnigenous value, in
T/m². The computed shaping reduces it, and $r_\mathrm{sing}$ becomes about ten times smaller than
with $X_2 = 0$. $r_\mathrm{sing}$ estimates the first singularity of the quadratic near-axis map.
It is not a proven usable radius.

```{literalinclude} ../../examples/18_second_order_qi_splines.py
:language: python
:caption: examples/18_second_order_qi_splines.py
```

```{literalinclude} ../../examples/18_second_order_qi_splines.toml
:language: toml
:caption: examples/18_second_order_qi_splines.toml
```
