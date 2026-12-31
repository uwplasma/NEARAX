# Search for a practical quasi-isodynamic field

Changes the axis and the spline profiles of $B_0$, $d/\kappa$ and $X_2$ by least squares until the
field is close to quasi-isodynamic at second order, has a magnetic well, is Mercier stable near the
axis at 1 % beta and keeps a usable shape at an aspect ratio near 10. Run
`python examples/20_qi_seed_search.py`. The search needs SciPy.

```{figure} ../_static/figures/example_20.png
:width: 100%
:alt: Boundary coloured by field strength, and field strength in Boozer angles at the boundary.

Boundary and field strength at $r = 0.094$ m, with one field line (dashed).
```

The targets are at the top of the script. Set `MINIMUM_IOTA` away from low-order rationals, since
the fit usually stops at this limit. {func}`nearax.mercier_diagnostics` covers quasisymmetric fields
only, so the script evaluates the general leading-order terms of {cite:t}`landreman2020magnetic`.

`examples/20_qi_seed_search.toml` holds a finished design found with a longer list of targets,
which also contain the effective ripple. Run it with
`nearax examples/20_qi_seed_search.toml --pretty`.

Stability near the axis does not mean stability at finite radius, so check each design with VMEX.
With `mpol = 8`, `ntor = 32` and 101 surfaces at the full radius:

| | search result | finished design |
| --- | --- | --- |
| Mercier stable for normalized flux $s$ | 0.09 to 0.99 | 0.07 to 0.41 |
| effective ripple at $s = 0.25$, $0.9$ | 0.58 %, 0.88 % | 0.13 %, 0.51 % |
| aspect ratio | 9.71 | 9.88 |
| elongation near the axis | 7.0 | 7.1 |
| elongation of the VMEX boundary | 9.5 | 8.3 |
| largest over smallest width of the VMEX boundary | 5.0 | 7.0 |

The ripple comes from NEO_JAX 1.3.2 with 128 nodes per field period, 16 pitch nodes, 64 nodes per well
and 6 toroidal turns (`RippleBudget`), and 16 by 32 Boozer modes. The default sampling is too coarse for
a field with one period and can miss up to a third of the ripple in similar designs. The elongation of
the VMEX boundary is that of an ellipse with the same area and perimeter as the cut at constant toroidal
angle. For bent cuts it is much larger than the ratio of the widths.

The lower end of the stable range depends on the resolution. With 51 surfaces it is 0.14 and 0.12,
and the finished design is then stable only up to 0.34.

```{literalinclude} ../../examples/20_qi_seed_search.py
:language: python
:caption: examples/20_qi_seed_search.py
```

```{literalinclude} ../../examples/20_qi_seed_search.toml
:language: toml
:caption: examples/20_qi_seed_search.toml
```
