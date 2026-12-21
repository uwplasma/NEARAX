# First-order quasi-isodynamic field

The one-period buffered case of {cite:t}`plunk2019direct`, section 8.2: solve for $\iota$ and
draw $|B|$ on a flux surface in Boozer angles. Away from the field extrema the contours close
poloidally, and field lines see wells of equal width except in the buffers next to the field maximum.
{doc}`../theory/first_order` gives the equations.
Reproduce the figure with `python examples/16_first_order_qi.py`.

```{figure} ../_static/figures/example_16.png
:width: 75%
:alt: Contours of field strength in Boozer angles with one field line.

Field strength at $r = 0.02$ m, with one field line (dashed) and the buffer edges (dotted).
```

```{literalinclude} ../../examples/16_first_order_qi.py
:language: python
:caption: examples/16_first_order_qi.py
```
