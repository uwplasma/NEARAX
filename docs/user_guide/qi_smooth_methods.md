# Smooth Quasi-Isodynamic (QI) Parameterizations

## 1. Why Buffer Zones Are Non-Smooth

In a first-order quasi-isodynamic (QI) near-axis expansion, the magnetic field strength is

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

## 2. Field-Line Label Modes (`omn_method`)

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

### Comparison Summary

| `omn_method` | Smoothness | $a'(0)$ at minimum | Label spectrum decay | Typical use |
| --- | --- | --- | --- | --- |
| `"buffer"` | $C^2$ (piecewise) | $1$ (analytic interior, numerical ringing) | Algebraic | Analytic interior comparisons |
| `"non-zone"` | $C^1$ (periodic) | $1$ | Algebraic | Default `pyQIC`-compatible QI |
| `"non-zone-smoother"` | $C^3$ (periodic) | $1$ | Algebraic | Smoother global polynomial |
| `"non-zone-fourier"` | $C^\infty$ | $\neq 1$ (truncation error) | Exponential | Legacy 5-mode comparison only |
| `"simple-fourier"` | $C^\infty$ | $1$ (exact to $O(y^{2k})$) | Exponential | Smooth QI optimization candidate |
| `"fourier"` | $C^\infty$ | User-controlled | Exponential | Gradient-based optimization over `label_svals` |

### Smoothness Trade-Offs and Axis-Limited Resolution

Run `python examples/17_qi_smoothness_comparison.py` (optionally with `--plot`) to compare six configurations on the one-period QI axis of {cite:t}`jorge2022single` at `nphi = 301`: five `omn_method` label modes (`"buffer"`, `"non-zone"`, `"non-zone-smoother"`, `"non-zone-fourier"`, `"simple-fourier"`) plus a degree-7 `d_over_curvature_spline` amplitude variant (see {doc}`../examples/17_qi_smoothness_comparison`).

- Smooth global Fourier labels (`"simple-fourier"`, `"fourier"`) eliminate derivative jumps in $a(\varphi)$, at the cost of a nonzero departure from exact omnigenity across the period rather than confining the analytic departure to a buffer of width $\delta$.
- Spectral convergence of the full solution also depends on the axis itself: on the strongly shaped one-period axis of {cite:t}`jorge2022single` in `float64` (`JAX_ENABLE_X64=1`), rapid variation of torsion and $d/\kappa$ near the curvature zero limits the upper-half **cylindrical-$\phi$** `rfft(sigma)` RMS tail normalized by its peak mode ($\approx 3.2\times 10^{-6}$ to $4.1\times 10^{-6}$) and `grad_B_axis` relative trace ($\approx 4.8\times 10^{-3}$ to $6.3\times 10^{-3}$) at `nphi = 301` across all six configurations.

## 3. First-Order Amplitude Parameterizations (`d`)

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

## 4. Numerical and Compatibility Caveats

1. **5-mode `"non-zone-fourier"` slope warning:** Truncating `"non-zone"` to 5 sine modes breaks exact omnigenity at the field minimum: $a'(0) = 1.02, 1.06, 1.13, 1.29$ for $k = 1, 2, 3, 5$ instead of $1$. Prefer `"simple-fourier"` (which guarantees $a'(0) = 1$ for every $k$) for new studies.
2. **`pyQIC` compatibility notes:**
   - For `k_second_order_SS`, NEARAX differentiates the full multi-harmonic $B_0(\varphi)$ via `jax.jvp`, whereas `pyQIC` (`qic/init_axis.py`) uses only the first harmonic of $B_0$. The two agree for single-harmonic $B_0$ and differ when higher `B0_vals` harmonics are nonzero.
   - For `"non-zone-fourier"`, NEARAX projects on the true period $2\pi/n_\mathrm{fp}$ for any `nfp`, whereas `pyQIC` (`qic/calculate_r1.py`) hardcodes factor `2` in the sine projection, so they agree for `nfp = 2` and differ for other `nfp`.
3. **Caller spline resolution responsibility:** `d_over_curvature_spline` does not reject knot counts that exceed the toroidal grid's Nyquist limit. Keep `len(d_over_curvature_spline) << nphi / 2` to avoid aliasing.
4. **Grid resolution for $\nabla\mathbf{B}$:** Near the curvature zero at the field maximum, $\tau$ and $d/\kappa$ vary rapidly regardless of label smoothness. The trace of `grad_B_axis` is a divergence diagnostic rather than a bound on the full gradient error. For the one-period configuration of {cite:t}`jorge2022single`, `nphi = 301` and `401` keep the relative trace ratio below 1 % and 0.1 %, respectively. Compare results on finer grids to verify gradient accuracy for other configurations.

## 5. Usage Example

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
