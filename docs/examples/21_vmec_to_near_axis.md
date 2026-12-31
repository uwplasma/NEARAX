# VMEC equilibrium to near-axis field

Finds the near-axis field of three published quasisymmetric equilibria from their `wout` files:
the precise QA and QH of [Landreman and Paul (2022)](https://doi.org/10.1103/PhysRevLett.128.035001)
and a [three-period QA](https://github.com/rogeriojorge/QA_nfpX). It needs
`python -m pip install vmex` and `NEARAX_RUN_VMEX=1`, and downloads the files.

```python
fit = nax.from_vmec("wout_precise_QA.nc")
fit.solution.etabar, fit.solution.B2c, fit.solution.inputs.axis   # a normal NEARAX solution
fit.deviation("B1c") / fit.mean("B1c")                            # zero in exact quasisymmetry
fit.iota, fit.solution.iota                                       # from VMEC, from the solution
```

`from_vmec` also takes a solved VMEX state ({func}`~nearax.to_vmex_problem`). JAX then
differentiates the fit with respect to the parameters of the equilibrium.

```{figure} ../_static/figures/example_21.png
:width: 100%
:alt: Profiles of the precise QH equilibrium and of its near-axis solution in six panels.

Precise QH equilibrium (solid) and its near-axis solution (dashed).
```

## Method

VMEX reads the equilibrium and `booz_xform_jax` gives its harmonics in Boozer angles. Each harmonic
with poloidal number $m$ is fitted by $s^{m/2}(c_0 + c_1 s + \dots)$ on the inner surfaces, with
$r = \sqrt{2|\psi_\mathrm{edge}| s/B_0}$. The leading coefficients are the profiles of

$$
|B| = B_0 + r\,(B_{1c}\cos\vartheta + B_{1s}\sin\vartheta)
    + r^2 (B_{20} + B_{2c}\cos 2\vartheta + B_{2s}\sin 2\vartheta).
$$

Then $\bar\eta = \langle B_{1c}\rangle/B_0$, and $B_{2c}$, $B_{2s}$ are means over the Boozer
angle. $I_2$ and $p_2$ are the slopes of the current and the pressure in $r^2$, and $\sigma(0)$
comes from the shape of the surfaces. $B_{20}$ and $\iota$ are results of the near-axis equations,
so their agreement with the equilibrium tests the fit.

VMEC angles are left-handed, so $\iota$ and the current change sign. The magnetic axis fixes the
helicity. A field whose largest $m = 1$ harmonic has another helicity raises `ValueError`.

## Quality of the fits

| Equilibrium | rms $B_{1c}/\langle B_{1c}\rangle$ | $\iota$ VMEC | $\iota$ near axis | with `polish=True` | $B_{20}$ VMEC | $B_{20}$ near axis |
| --- | --- | --- | --- | --- | --- | --- |
| precise QA | 0.1 % | -0.4234 | -0.4226 | -0.4233 | -0.2115 | -0.2117 |
| precise QH | 0.7 % | 1.2385 | 1.2438 | 1.2386 | 0.0381 | 0.0362 |
| QA, 2 periods | 0.3 % | -0.2226 | -0.2245 | -0.2231 | -0.608 | -0.600 |
| QA, 3 periods | 3 % | -0.283 | -0.336 | -0.285 | -2.42 | -2.74 |
| QA, 4 periods | 8 % | -0.400 | -0.586 | -0.403 | -3.82 | -3.92 |

The fit is good when the equilibrium is quasisymmetric at its axis. The equilibria with three and
four periods are not, and their $\iota$ is wrong by 19 % and 46 %. `polish=True` moves the axis,
$\bar\eta$ and $B_{2c}$ by least squares and recovers $\iota$. The axis moves by 1.5 % and 2.5 %
of the largest fitted $r$, and the variation of $B_{20}$ grows.

Radial resolution limits the good cases. VMEC is least accurate near the axis, and its error in
$|B|$ is divided by $r^2$ in $B_{20}$ and $B_{2c}$. With 50, 101 and 201 surfaces the precise QA
gives $B_{2c}$ = 0.232, 0.255 and 0.265 T/m², against the published 0.269. The precise QH gives a
VMEC $\iota$ of 1.2385, 1.2409 and 1.2416, which approaches the near-axis value, so `polish` would
follow a mesh error there. Use at least 100 surfaces.

```{literalinclude} ../../examples/21_vmec_to_near_axis.py
:language: python
:caption: examples/21_vmec_to_near_axis.py
```
