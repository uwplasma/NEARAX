# VMEC export

## Boundary on a uniform cylindrical grid

A near-axis surface at radius $r$ is naturally parametrized by the axis angle $\phi_0$ of
its foot point, not by the cylindrical angle $\phi$ that VMEC {cite}`hirshman1983vmec` uses.
For each $(\theta, \phi_0)$ the displacement
$X\mathbf n + Y\mathbf b + Z\mathbf t$ (untwisted coefficients through the solved order,
including the $r^3$ correction) is added to the axis point, interpolated periodically in
$\phi_0$ (by a $C^2$ periodic cubic spline in Hermite form for quasisymmetric solutions,
and by the trigonometric interpolant for quasi-isodynamic solutions, whose axis grid does
not start at $\phi=0$, while {meth}`~nearax.near_axis.near_axis.interpolated_array_at_point`
on the legacy adapter stays linear), and converted to

$$
R = \sqrt{(R_0 + \Delta_R)^2 + \Delta_\phi^2},\qquad
\phi = \phi_0 + \operatorname{atan2}\left(\Delta_\phi, R_0 + \Delta_R\right),\qquad
Z = Z_0 + \Delta_Z .
$$

{func}`~nearax.uniform_cylindrical_surface` solves $\phi(\theta,\phi_0) = \phi_j$ for
$\phi_0$ on the whole $(\theta, \phi)$ grid at once with 6 Newton steps, and the derivative
$\partial\phi/\partial\phi_0$ comes from a JVP. {func}`~nearax.vmec_boundary` reports
the largest angle residual against a tolerance of $100\,\epsilon_\mathrm{mach}$ by default,
and a convergence flag (a value, so the function stays jittable).

## Fourier coefficients

A two-dimensional FFT of $R$ and $Z$ on the $n_\theta\times n_\phi$ grid gives

$$
R = \sum_{m=0}^{m_\mathrm{pol}}\sum_{n=-n_\mathrm{tor}}^{n_\mathrm{tor}}
\left[R^{bc}_{mn}\cos(m\theta - nn_\mathrm{fp}\phi) + R^{bs}_{mn}\sin(m\theta - nn_\mathrm{fp}\phi)\right],
$$

and likewise $Z$ with $Z^{bc}$, $Z^{bs}$. All four families are computed, so asymmetric
axes are supported, and `LASYM = T` is written when any $R^{bs}$ or $Z^{bc}$ exceeds the
coefficient tolerance. The surface is rebuilt from the retained modes and the maximum $R$
and $Z$ reconstruction errors are reported. Arrays have shape `(2 ntor + 1, mpol + 1)`,
toroidal index from $-n_\mathrm{tor}$ to $n_\mathrm{tor}$. The resolutions must satisfy
$n_\theta\ge 2(m_\mathrm{pol} + 1)$ and $n_\phi\ge 2n_\mathrm{tor} + 1$.

## The `&INDATA` file

{func}`~nearax.to_vmec` refuses to write a file if the angle inversion did not
converge, then writes:

| entry | value |
|---|---|
| `MPOL` | `mpol + 1` |
| `NTOR`, `NFP` | `ntor`, $n_\mathrm{fp}$ |
| `PHIEDGE` | $\pi r^2B_0$ (quasi-isodynamic: $\pi r^2\bar B$, with $\bar B$ the mean of $B_0(\varphi)$) |
| `AM` (power series) | $(-p_2r^2,\ p_2r^2)$, i.e. $p(s) = -p_2r^2(1 - s)$ with $s$ the normalized flux |
| `CURTOR`, `NCURR = 1`, `AC = 1` | $2\pi s_\psi I_2r^2/\mu_0$ |
| `RAXIS_CC`, `RAXIS_CS` | `rc`, `-rs` |
| `ZAXIS_CC`, `ZAXIS_CS` | `zc`, `-zs` |
| boundary | every `RBC`, `ZBS` (and `RBS`, `ZBC` if `LASYM`) above the tolerance |

plus the numerical controls of {class}`~nearax.VmecInputParameters`
(`DELT`, `NSTEP`, `TCON0`, `NS_ARRAY`, `FTOL_ARRAY`, `NITER_ARRAY`). The header comments
record the radius, order, resolution and conversion diagnostics.

**MPOL convention.** `mpol` is the highest poloidal index in the boundary. VMEC keeps modes
$m < \mathrm{MPOL}$, so the file has `MPOL = mpol + 1`. pyQSC writes `MPOL = mpol`, and VMEC
then silently drops its $m = \mathrm{mpol}$ row. The same convention holds for
{func}`~nearax.to_vmex_problem`.

**Sign of $\iota$.** Both codes use the same toroidal angle, and the axis sine coefficients are
negated because VMEC's series use $\sin(m\theta - nN_{fp}\phi)$. The poloidal angles differ:
VMEC's flux coordinates are left-handed (`signgs = -1`), while the Boozer coordinates here
have the handedness $s_G s_\psi$. Hence $\iota = -s_G s_\psi\,\iota_\mathrm{VMEC}$.
`VmexRadialQuantities.iota` has the sign of the near-axis solution and `iota_vmec` keeps
VMEC's. The toroidal mode number $(\iota - \iota_N)/N_{fp}$ of the field strength changes sign
in the same way, which gives the default `helicity_n` of {func}`~nearax.to_vmex_problem`.

## Largest radius

{func}`~nearax.to_vmec` warns about two different limits:

- **The expansion.** From `r_singularity` on, the near-axis surfaces touch.
- **The start of VMEC.** VMEC guesses the inner surfaces by scaling the boundary to the axis. For
  strongly shaped axes this guess folds over well below `r_singularity`. VMEC then tries another
  axis, which helps in some cases only. The warning gives a smaller
  radius at which no fold was detected on the sampled grid.

Twenty runs of VMEX 0.18.2 on eight axes, with 31 surfaces: all 12 inputs without a fold
started. Of the 8 with a fold, 2 converged, 2 were stopped after 170 s and 4 did not start.

## Quasi-isodynamic boundaries

At first order each section normal to the axis is a centred ellipse of area $\pi r^2\bar B/B_0$,
so by Pappus' theorem the boundary encloses exactly

$$
V = \pi r^2\bar B\oint\frac{d\ell}{B_0},
$$

which the tests compare with the volume of the exported Fourier series. The field inside
agrees with the first-order one up to $O(r^2)$ {cite}`plunk2019direct`. Seeing this needs force
residuals near $10^{-16}$, the default of {class}`~nearax.VmecInputParameters`: for the case
of example 16 at $r = 0.025$ m, $10^{-12}$ gives half the converged difference in $\iota$.

For one case with two field periods at $r = 0.04$, $0.028$ and $0.02$ m, the differences from
VMEX on the axis fall as $r^{1.9}$: from 1.5 % to 0.4 % in $\iota$ and from 0.013 T to 0.0034 T
(rms) in $|B|$, whose mean is close to 1 T. With the resolution errors the fitted order lies
between 1.6 and 2.2 for $\iota$ and between 1.8 and 2.0 for $|B|$. This comparison covers the
axis only, and $|B|$ away from it is not compared.

These boundaries need more toroidal modes than quasisymmetric ones, and the default `ntor = 14`
is too low for the non-zone label. For one field period at $r = 0.02$ m:

| label | `ntor` | relative volume error | largest error in $R$ |
|---|---|---|---|
| buffer | 30 | $3\times10^{-9}$ | $9\times10^{-6}$ m |
| non-zone | 30 | $5\times10^{-5}$ | $1.4\times10^{-3}$ m |
| non-zone | 60 | $2\times10^{-6}$ | $3\times10^{-4}$ m |
| non-zone | 90 | $9\times10^{-8}$ | $5\times10^{-5}$ m |

In this case use `ntor` of at least 60 for the non-zone label, with `ntor_max` raised to match and
$n_\phi\ge 2n_\mathrm{tor}+1$, and check `maximum_R_reconstruction_error`.

For both quasisymmetric (`Qsc`) and quasi-isodynamic (`Qic`) finite-radius boundaries,
`order="r3"` adds the $O(r^3)$ flux-constraint correction ({doc}`third_order`); the on-axis
field of the fixed-boundary equilibrium then differs from $B_0$ by $O(r^4)$ instead of
$O(r^2)$. Observing fourth-order scaling in practice requires a smooth, well-resolved boundary
and converged equilibrium solver (as verified on smooth vacuum examples), and is not guaranteed
at coarse resolution or for non-smooth labels.

## Scope

The export is a fixed-boundary input at a chosen radius. The on-axis $\iota$ of the
resulting equilibrium agrees with the near-axis value only asymptotically, with an error
that grows like $r^2$. VMEC2000 9.0 runs of the QA example, kept in the study repository
[plasma-coil-fields](https://github.com/rogeriojorge/plasma-coil-fields/tree/pyqsc-jax-validation/pyqsc_jax_validation), give relative differences of
0.06 % at $r = 0.0025$ m and 17 % at $r = 0.03$ m. The default test uses the saved
on-axis transform at $r = 0.0025$ m. Set `NEARAX_VMEC_REFERENCE` to check the
original `wout` file. Agreement at small
radius does not make a truncated boundary accurate far from the axis.
