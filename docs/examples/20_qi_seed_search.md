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

Near the axis the field is close to quasi-isodynamic. At this radius some contours of $B$ close locally.

The targets are at the top of the script. The fit usually stops at `MINIMUM_IOTA`. With 0.645 the VMEX
profile, 0.630 to 0.657, lies between 5/8 and 2/3, but only 0.005 above 5/8. With 60 evaluations the end
point still depends on the start. With 200 evaluations, starts that differ by 1 % end at the same field.

{func}`nearax.mercier_diagnostics` covers quasisymmetric fields only, so the script evaluates the
general leading-order terms of {cite:t}`landreman2020magnetic`.

`examples/20_qi_seed_search.toml` holds a finished design found with a longer list of targets,
which also contain the effective ripple. Run it with
`nearax examples/20_qi_seed_search.toml --pretty`.

Stability near the axis does not mean stability at finite radius, so check each design with VMEX.
With `NTOR = 32` and 101 surfaces at the full radius:

| | search result | finished design |
| --- | --- | --- |
| `MPOL` of the run | 8, as the script writes it | 9 |
| Mercier stable for normalized flux $s$ | 0.07 to 0.99 | 0.07 to 0.41 |
| effective ripple at $s = 0.25$, $0.9$ | 0.40 %, 0.87 % | 0.13 %, 0.51 % |
| rotational transform, smallest and largest | 0.630, 0.657 | 0.641, 0.643 |
| aspect ratio | 9.36 | 9.88 |
| elongation near the axis | 7.0 | 7.1 |
| elongation of the VMEX boundary | 8.8 | 8.3 |
| largest over smallest width of the VMEX boundary | 6.3 | 7.0 |

The ripple comes from NEO_JAX 1.3.2 with 128 nodes per field period, 16 pitch nodes, 64 nodes per well
and 6 toroidal turns (`RippleBudget`), and 16 by 32 Boozer modes. The default sampling is too coarse for
a field with one period and can miss up to a third of the ripple in similar designs. The elongation of
the VMEX boundary is that of an ellipse with the same area and perimeter as the cut at constant toroidal
angle. For bent cuts it is much larger than the ratio of the widths.

The upper end of the stable range of the finished design depends on `MPOL`. It is 0.57 with `MPOL = 8`,
0.41 with 9 and 0.44 with 11. The range of the search result is the same with 8, 9 and 11.
`to_vmec` takes the highest poloidal index, so its `mpol=7` gives `MPOL = 8`.

The lower end of the stable range depends on the number of surfaces. With 51 surfaces it is 0.12 for both,
and the finished design is then stable only up to 0.38 with `MPOL = 9`.

```{literalinclude} ../../examples/20_qi_seed_search.py
:language: python
:caption: examples/20_qi_seed_search.py
```

```{literalinclude} ../../examples/20_qi_seed_search.toml
:language: toml
:caption: examples/20_qi_seed_search.toml
```
