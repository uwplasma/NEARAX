# Second-order quasi-isodynamic fields at finite pressure

Cases like those of {doc}`18_second_order_qi_splines` with $p_2 < 0$, and four field periods instead
of three. Only the one-period pair isolates the effect of pressure. The two-period case also changes
the amplitude and $X_2$ profiles. The computed shaping $X_2$ does not depend on $p_2$, so the deviation of the first case is
the same as in vacuum, while $\beta_0$, $\beta_1$, $B_{20}$ and $r_\mathrm{sing}$ change. Run
`python examples/19_finite_beta_qi_r2_r3.py`, or the first case from
`nearax examples/19_finite_beta_qi_r2_r3.toml --pretty`.

```{figure} ../_static/figures/example_19.png
:width: 100%
:alt: Field strength in Boozer angles for one, two and four field periods at finite pressure.

Field strength at $r = 0.0125$ m, with one field line (dashed).
```

| case | $p_2$ [Pa/m²] | $\iota$ | $r_\mathrm{sing}$ [m] | deviation | $\max\lvert\beta_0\rvert$ | $\max\lvert\beta_1\rvert$ |
| --- | --- | --- | --- | --- | --- | --- |
| one period, 24 knots | $-2.5\times10^5$ | -0.59028 | 0.0783 | 0.1263 | 0.248 | 2.520 |
| two periods, prescribed $X_2$ | $-1.5\times10^6$ | -1.19559 | 0.4278 | 5.4085 | 0.657 | 9.100 |
| four periods, prescribed $X_2$ | $-2.0\times10^6$ | -2.18202 | 0.1664 | 24.6322 | 0.391 | 6.719 |

The pressure on the axis is $-p_2 r^2$, only 39 Pa for the first case at this radius. Raise the
radius, below $r_\mathrm{sing}$, or $|p_2|$ for more. $r_\mathrm{sing}$ is an estimate from the
quadratic map, and accuracy up to it is not established.

```{literalinclude} ../../examples/19_finite_beta_qi_r2_r3.py
:language: python
:caption: examples/19_finite_beta_qi_r2_r3.py
```

```{literalinclude} ../../examples/19_finite_beta_qi_r2_r3.toml
:language: toml
:caption: examples/19_finite_beta_qi_r2_r3.toml
```
