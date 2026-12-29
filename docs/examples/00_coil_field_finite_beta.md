# Coil and plasma field on a database stellarator

Uses the bundled rounded configuration 52521 from the [stellarator database](https://stellarator.physics.wisc.edu/)
{cite}`curvo2025deep`, solves it to `order="r3"`
with finite pressure and $I_2 = 0$, and draws the axis, a surface at the singular radius and
three arrow fields along the axis: the total field direction, a simple pressure-driven
plasma-field model built inline from $\beta = -\mu_0p_2r_\mathrm{sing}^2/B_0^2$, and their
difference as the coil field. The inline model is illustrative, while the package's matched
plasma field is {doc}`10_plasma_external_field_jet`.

```{figure} ../_static/figures/example_00.png
:width: 75%
:alt: Magnetic axis and surface for configuration 52521 with three sets of field vectors.

The arrows show the total field direction (green), model plasma contribution (blue)
and inferred coil contribution (red) for configuration 52521.
```

```{literalinclude} ../../examples/00_coil_field_finite_beta.py
:language: python
:caption: examples/00_coil_field_finite_beta.py
```
