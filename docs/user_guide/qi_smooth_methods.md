# Smooth quasi-isodynamic (QI) parameterizations

## 1. Why buffer zones are non-smooth

In a quasi-isodynamic (QI) near-axis expansion (`order="r1"`, `"r2"`, or `"r3"`), the first-order magnetic field strength is

$$
B(r, \vartheta, \varphi) = B_0(\varphi)\Big[1 + r\,d(\varphi)\cos\big(\vartheta - \alpha(\varphi)\big)\Big],
\qquad
\alpha(\varphi) = \iota_N\,a(\varphi) + \pi\left(\tfrac12 - s_G s_\psi h\right),
$$

where $y \equiv \varphi - \pi/n_\mathrm{fp} \in [-\pi/n_\mathrm{fp}, \pi/n_\mathrm{fp}]$ is the Boozer angle measured from the field minimum. Exact first-order omnigenity requires $a(\varphi) = y$ everywhere, which has a jump discontinuity of $2\pi/n_\mathrm{fp}$ at the field maximum ($\varphi = 0 \equiv 2\pi/n_\mathrm{fp}$).

To make $a(\varphi)$ periodic, {cite:t}`plunk2019direct` introduced **buffer zones** of width $\delta$ around $\varphi = 0$ using a piecewise quartic polynomial joined with $C^2$ continuity at the buffer edges $\varphi = \delta$ and $\varphi = 2\pi/n_\mathrm{fp} - \delta$. Because the third derivative $a'''(\varphi)$ jumps at the buffer edges:

- The spectral derivative $D_\varphi a$ exhibits Gibbs ringing at finite $n_\phi$, leaking small nonzero values of $w = 1 - D_\varphi a$ into the analytic interior.
- The Fourier coefficients of the piecewise $C^2$ label $a(\varphi)$ itself decay only **algebraically** ($O(k^{-4})$) rather than exponentially.
- The convergence and spectral decay of the full solution ($\sigma$, $X_1$, $Y_1$, $\nabla\mathbf{B}$, and VMEC boundary modes) depend on both the label and the regularity of the axis geometry and amplitude $d(\varphi)$.

{func}`nearax.Qic` provides smooth global and spectral alternatives for both the field-line label $a(\varphi)$ and the first-order amplitude $d(\varphi)$.

## 2. Field-line label modes (`omn_method`)

With $x = n_\mathrm{fp}\,y / \pi \in [-1, 1]$ and $y = \varphi - \pi/n_\mathrm{fp}$, `Qic(..., omn_method=...)` supports six parameterizations of $a(\varphi)$ and its window factor $w(\varphi) = 1 - a'(\varphi)$:

1. **`"non-zone"`** ({cite:t}`camachomata2022direct`, default):

   $$
   a(y) = y - \frac{\pi}{n_\mathrm{fp}} x^{2k+1},
   \qquad
   w(y) = (2k+1)\,x^{2k},
   $$

   where $k =$ `k_buffer`. Smooth everywhere except a jump in $a''$ at the field maximum ($x = \pm 1$).

2. **`"buffer"`** ({cite:t}`plunk2019direct`):

   $$
   a(y) = y - \mathrm{sign}(y)\frac{\pi}{n_\mathrm{fp}}\left(1 - 2u + 2u^3 - u^4\right),
   \qquad
   u = \mathrm{clip}\!\left(\frac{\pi/n_\mathrm{fp} - |y|}{\delta},\,0,\,1\right).
   $$

   Analytically exact omnigenity ($w = 0$) outside the buffer, with $C^2$ continuity at the buffer edges. Because `Qic` computes $w = 1 - D_\varphi a$ numerically with the spectral differentiation matrix, Gibbs ringing from the $a'''$ jump leaks into the interior (for example, $\max |w| \approx 1.35\times 10^{-3}$ inside $|y| < 0.8\pi$ at `nphi = 301` on the axis of {cite:t}`jorge2022single`).

3. **`"non-zone-smoother"`** ({cite:t}`camachomata2022direct`):

   $$
   a(y) = y - \frac{\pi}{n_\mathrm{fp}}\frac{x^{2k+1} - \nu\,x^{2p+1}}{1 - \nu},
   \qquad
   \nu = \frac{k(2k+1)}{p(2p+1)},
   $$

   where $k =$ `k_buffer` and $p =$ `p_buffer` ($p \ne k$). Cancels the $a''$ jump at the field maximum ($C^3$ periodic, since $a'''$ is even and continuous while $a^{(4)}$ jumps).

4. **`"simple-fourier"`** ({cite:t}`rodriguez2025near`):

   $$
   a(y) = \sum_{m=1}^{k} \frac{2(-1)^{m+1}}{m\,n_\mathrm{fp}}\binom{2k}{k+m}\binom{2k}{k}^{-1}\sin(m n_\mathrm{fp} y).
   $$

   $C^\infty$ periodic, matching omnigenity to order $a(y) = y + O(y^{2k+1})$ at the field minimum with exact $a'(0) = 1$ ($w(0) = 0$). Available as a smooth optimization candidate (e.g., $k = 3$ or $k = 5$), trading departure from exact omnigenity near the field maximum for exponential spectral decay of the label.

5. **`"non-zone-fourier"`**:
   First five sine modes ($m = 1, \dots, 5$) of the `"non-zone"` label, computed via Gauss-Legendre quadrature for any `nfp` and `k_buffer`. $C^\infty$ periodic, subject to the slope and `pyQIC` caveats below.

6. **`"fourier"`**:

   $$
   a(y) = \sum_{m} s_m \sin(m n_\mathrm{fp} y), \qquad s_m = \texttt{label\_svals[m]}.
   $$

   $C^\infty$ periodic and fully differentiable with respect to `label_svals` for direct optimization. `label_svals` is required when `omn_method="fourier"` and raises `ValueError` if passed with any other `omn_method`.

### Which method to use

| `omn_method` | continuous derivatives of $a$ | first jump and its size | $\max\lvert w\rvert$, lower half | $\max\lvert w\rvert$, $\lvert y\rvert<0.8\pi$ | when to use |
| --- | --- | --- | --- | --- | --- |
| `"buffer"` | 2 | $a^{(3)}$ at the zone edges, $12\pi/(n_\mathrm{fp}\delta^3)$ = 152 | $2.46\times10^{-5}$ | 0.0014 | omnigenity outside the zones matters most, `order="r1"` |
| `"non-zone"` | 1 | $a''$ at the maximum, $4k(2k+1)n_\mathrm{fp}/\pi$ = 26.7 | 0.1059 | 1.7902 | default, comparison with `pyQIC` |
| `"non-zone-smoother"` | 3 | $a^{(4)}$ at the maximum, 143 | 0.2069 | 2.2511 | as `"non-zone"` with a continuous $a''$ |
| `"non-zone-fourier"` | all | none | 0.2442 | 1.8005 | comparison with `pyQIC`, low `k_buffer` |
| `"simple-fourier"` | all | none | 0.1217 | 2.4188 | new smooth designs, `order="r2"` and `"r3"` |
| `"fourier"` | all | none | set by `label_svals` | set by `label_svals` | optimization over the label |

The sizes hold for the one-period case of {doc}`../examples/17_qi_smoothness_comparison`
($\delta = 0.2\pi$, $k = 3$, $p = 4$, and $k = 5$ for `"simple-fourier"`), which prints $w$. Exact
omnigenity is $w = 0$. The lower half is $|y| < \pi/2$, where $B_0$ is below its mean. A spline for
$d/\kappa$ or $B_0$ has six continuous derivatives and leaves $a$ and $w$ unchanged.

- No method is best in every column. Smoother labels depart from omnigenity over more of the well.
- All six cases share one analytic axis, so the label adds no jump in curvature or torsion. The axis
  also limits the resolution: at `nphi = 301` the $\sigma$ tail ($3.2$ to $4.1\times 10^{-6}$) and the
  trace error of `grad_B_axis` ($4.8$ to $6.3\times 10^{-3}$) are similar for all of them.
- In the one-period comparison at $r = 0.02$ m of {doc}`../theory/vmec`, use `ntor` of at least 60
  for `"non-zone"`, while 30 is enough for `"buffer"`. Raise `ntor_max` to match, keep
  $n_\phi \ge 2n_\mathrm{tor} + 1$ and check `maximum_R_reconstruction_error`. These are not
  cutoffs for other cases. VMEX has been compared with near-axis fields on different axes for
  different labels, so those checks do not rank the methods.

## 3. First-order amplitude parameterizations (`d`)

In {func}`nearax.Qic`, the first-order amplitude $d(\varphi)$ is the sum of four additive terms:

$$
d(\varphi) = \kappa(\varphi)\left[\sum_m \bar{d}_m \cos(m n_\mathrm{fp}\varphi) + S(\varphi)\right]
+ \sum_m d_m \sin(m n_\mathrm{fp}\varphi)
+ k_{SS}\,\frac{B_0'(\varphi)}{B_0(\varphi)},
$$

where:

- `d_over_curvature`: scalar $\bar{d}_0$ or 1D array of cosine modes $\bar{d}_m$.
- `d_over_curvature_spline`: 1D array of $N \ge 2$ values at equally spaced Boozer angles $\varphi \in [0, \pi/n_\mathrm{fp}]$ (from field maximum to minimum, inclusive). NEARAX constructs an even, periodic B-spline $S(\varphi)$ of **degree 7** ($C^6$ smooth) through these knots, evaluated directly in Boozer angle $\varphi$.
- `d_svals`: 1D array of sine modes $d_m$ (entry 0 has no effect).
- `k_second_order_SS`: scalar empirical shape parameter multiplying $B_0'(\varphi)/B_0(\varphi)$ (computed via `jax.jvp` for arbitrary `B0_vals`).

## 4. Numerical and compatibility caveats

1. **5-mode `"non-zone-fourier"` slope warning:** Truncating `"non-zone"` to 5 sine modes breaks exact omnigenity at the field minimum: $a'(0) = 1.02, 1.06, 1.13, 1.29$ for $k = 1, 2, 3, 5$ instead of $1$. Prefer `"simple-fourier"` (which guarantees $a'(0) = 1$ for every $k$) for new studies.
2. **`pyQIC` compatibility notes:**
   - For `k_second_order_SS`, NEARAX differentiates the full multi-harmonic $B_0(\varphi)$ via `jax.jvp`, whereas `pyQIC` (`qic/init_axis.py`) uses only the first harmonic of $B_0$. The two agree for single-harmonic $B_0$ and differ when higher `B0_vals` harmonics are nonzero.
   - For `"non-zone-fourier"`, NEARAX projects on the true period $2\pi/n_\mathrm{fp}$ for any `nfp`, whereas `pyQIC` (`qic/calculate_r1.py`) hardcodes factor `2` in the sine projection, so they agree for `nfp = 2` and differ for other `nfp`.
3. **Caller spline resolution responsibility:** `d_over_curvature_spline` does not reject knot counts that exceed the toroidal grid's Nyquist limit. Keep `len(d_over_curvature_spline) << nphi / 2` to avoid aliasing.
4. **Grid resolution for $\nabla\mathbf{B}$:** Near the curvature zero at the field maximum, $\tau$ and $d/\kappa$ vary rapidly regardless of label smoothness. The trace of `grad_B_axis` is a divergence diagnostic rather than a bound on the full gradient error. For the one-period configuration of {cite:t}`jorge2022single`, `nphi = 301` and `401` keep the relative trace ratio below 1 % and 0.1 %, respectively. Compare results on finer grids to verify gradient accuracy for other configurations.

## 5. Usage example

```python
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import nearax as nax

sol = nax.Qic(
    rc=[1.0, 0.0, -0.2],
    zs=[0.0, 0.0, 0.35],
    B0_vals=[1.0, 0.1],
    d_over_curvature=0.0,
    d_over_curvature_spline=[0.48, 0.52, 0.50, 0.54],
    omn_method="simple-fourier",
    k_buffer=5,
    nphi=301,
)
print(float(sol.iota))  # 0.659705

# Differentiate iota with respect to spline knot values:
grad_iota = jax.grad(
    lambda knots: nax.Qic(
        rc=[1.0, 0.0, -0.2],
        zs=[0.0, 0.0, 0.35],
        B0_vals=[1.0, 0.1],
        d_over_curvature=0.0,
        d_over_curvature_spline=knots,
        omn_method="simple-fourier",
        k_buffer=5,
        nphi=101,
    ).iota
)(jnp.array([0.48, 0.52, 0.50, 0.54]))
# [-0.28385, -0.21448, -0.15992, -0.22822]
```


## Spline profiles and second-order QI diagnostics

`Qic` accepts periodic degree-7 B-splines on uniform half-period knots in Boozer angle
$\varphi$ for stellarator-symmetric profile inputs {cite}`plunk2019direct,camachomata2022direct,rodriguez2025near`:

- `B0_spline`: even periodic degree-7 spline on $[0, \pi/n_\mathrm{fp}]$ (at least two knot
  values), mutually exclusive with `B0_vals`. The reference field `inputs.B0` equals its
  exact period average.
- `d_over_curvature_spline`: even periodic degree-7 spline on $[0, \pi/n_\mathrm{fp}]$ for
  $d / \kappa$ (additive with `d_over_curvature` for backwards compatibility).
- `X2c_spline`: odd periodic degree-7 spline vanishing at $0$ and $\pi/n_\mathrm{fp}$,
  given at interior knots $k\pi / (n_\mathrm{fp}(m + 1))$ for $k = 1, \dots, m$,
  mutually exclusive with `X2c_vals`.
- `X2s_spline`: even periodic degree-7 spline on $[0, \pi/n_\mathrm{fp}]$ (at least two
  knot values), mutually exclusive with `X2s_vals`.

The differentiable helpers `even_periodic_spline` and `odd_periodic_spline` reduce
coordinates modulo the full period and accept scalar, 1D, or N-D inputs.

### Second-order QI condition and turning-point regularity

For a stellarator-symmetric first-order QI field with a single magnetic well and simple
turning points at $\varphi = 0$ and $\varphi = \pi / n_\mathrm{fp}$, equal bounce
distance across field lines at $O(r^2)$ requires the QI-frame cosine harmonic
$B_{2c}^{\mathrm{QI}} = B_{2c}\cos 2\alpha + B_{2s}\sin 2\alpha$ to satisfy
{cite:t}`rodriguez2025near`

$$
B_{2c}^{\mathrm{QI}}(\varphi) = \frac{1}{4}\frac{d}{d\varphi}\!\left(\frac{B_0^2 d^2}{B_0'}\right).
$$

Writing $B_{2c}^{\mathrm{QI}} = B_0 \kappa X_{2c}^{\mathrm{QI}} + B_0(T_{2c}\cos 2\alpha + T_{2s}\sin 2\alpha)$
gives $X_{2c}^{\mathrm{QI}} = N / (B_0 \kappa)$, where

$$
N(\varphi) = \frac{1}{4} B_0^2 \frac{d}{d\varphi}\!\left(\frac{d^2}{B_0'}\right) + B_0\!\left(\frac{1}{2} d^2 - T_{2c}\cos 2\alpha - T_{2s}\sin 2\alpha\right).
$$

For $X_{2c}^{\mathrm{QI}}$ to remain nonsingular across the curvature zeros at the
turning points, the regularity condition $N(0) = N(\pi/n_\mathrm{fp}) = 0$ must hold
{cite}`rodriguez2025near`. `Qic(..., order="r3", qi_X2_knots=24)` builds this shaping in one
call, and `qi_X2_knots = 24` under `[second_order]` does the same in a TOML file. The knots are
computed again whenever the axis, field or amplitude changes, and do not depend on `p2`. The field
is then approximately quasi-isodynamic at second order, with the residual `B2c_qi_deviation_max`.

The closer fit costs radius. In the one-period vacuum example of
{doc}`../examples/18_second_order_qi_splines`, fitting 24 knots lowers the maximum $B_{2c}$
deviation from 2.5687 to 0.1263 T/m² and reduces the estimated singular radius from 0.7989 to
0.0762 m. `r_singularity` estimates the first singularity of the quadratic near-axis map. It is not
a proven usable radius. More knots are not shown to improve every case.

The helpers behind `qi_X2_knots` are:

- `qi_turning_point_consistency(solution)` returns `(values, residual)` evaluating
  $N(0), N(\pi/n_\mathrm{fp})$ and their squared norm.
- `evaluate_qi_X2(solution, X2s_qi=0.0)` constructs $(X_{2c}, X_{2s})$ satisfying the
  $B_{2c}^{\mathrm{QI}}$ target and warns when the turning-point residual is large.
- `project_qi_X2_splines(solution, n_knots_c=8, n_knots_s=9, X2s_qi=0.0)` projects
  $(X_{2c}, X_{2s})$ onto periodic degree-7 spline knots via weighted least squares.
- `qi_second_order_diagnostics(solution)` returns a `QiSecondOrderDiagnostics` dataclass
  containing the second-order QI omnigenity measures (`B2c_qi_deviation`,
  `B2c_qi_deviation_max`, `turning_point_residual`) together with stellarator-symmetry and
  spectral-resolution checks (`B20_even_symmetry_error`, `B2s_qi_odd_symmetry_error`).

{doc}`../examples/18_second_order_qi_splines` and {doc}`../examples/19_finite_beta_qi_r2_r3`
run this in vacuum and at finite pressure, from Python and from TOML.
