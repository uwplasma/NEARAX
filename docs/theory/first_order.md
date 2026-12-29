# First order

## The sigma equation

At first order the cross-section is an ellipse whose shape is fixed by $\bar\eta$ and the
axis curvature, and whose rotation is described by a periodic function $\sigma(\varphi)$.
Quasisymmetry at $O(r)$ requires {cite}`garren1991existence,landreman2019numerical`

$$
\frac{d\sigma}{d\varphi}
+ \iota_N\left[\frac{\bar\eta^4}{\kappa^4} + 1 + \sigma^2\right]
- 2\,\frac{\bar\eta^2}{\kappa^2}\left(\frac{I_2}{B_0} - s_\psi\tau\right)\frac{G_0}{B_0} = 0,
\qquad \sigma(0) = \sigma_0,
$$

with $G_0/B_0 = s_G\ell'$. For given $\bar\eta$, $I_2$ and axis, this is a periodic Riccati
equation whose unknowns are the function $\sigma$ and the number $\iota$.

## Discretization and Newton solve

The state vector has $n_\phi$ entries: $\iota$ in slot 0 and $\sigma(\varphi_j)$ for
$j = 1,\dots,n_\phi-1$. Slot 0 of $\sigma$ is replaced by the prescribed $\sigma_0$, which
removes the one redundant degree of freedom. The residual is the equation above at every
grid point, with $d/d\varphi$ the spectral matrix $D_\varphi$.

`solvers.dense_newton_root` solves it with damped Newton:

1. start from $\iota = 0$, $\sigma = \sigma_0$.
2. form the exact Jacobian with `jax.jacfwd` and solve for the full step.
3. halve the step (at most `max_backtracking_steps` times) until the infinity norm of the
   residual decreases. Only a decreasing step is accepted, so the returned iterate is the
   best one seen, and a failed line search stops the iteration.
4. stop when $\|F\|_\infty \le \max(\mathrm{atol}, \mathrm{rtol}\,\|F_0\|_\infty)$, when the
   step is below `step_tolerance`$\,(1 + \|x\|_\infty)$, or after `max_steps`.

The defaults in {class}`~nearax.RootSolveOptions` are
$\mathrm{atol} = \mathrm{rtol} = 10^{-13}$, 20 steps and 12 halvings. The QA example
converges in {{ qa_newton_iterations }} steps. The {class}`~nearax.RootSolveReport` holds
the initial and final residual, the tolerance used, the last step, the iteration and
backtracking counts, `converged`, `finite`, `stagnated` and `line_search_failed`, and a
Hager-Higham 1-norm condition estimate of the final Jacobian from its LU factors
{cite}`higham1988fortran` ($O(n^2)$). The exact 2-norm condition number (an SVD) is
computed only with `exact_condition_number=True` or `solve(..., diagnostics=True)`.
Non-convergence is reported, not raised: the candidate is returned with
`converged = False`.

## Implicit differentiation

The Newton candidate is passed through `stop_gradient` to SOLVAX's `root_solve`, which
attaches the implicit-function rule

$$
F(x^\star, p) = 0\quad\Rightarrow\quad
\frac{dx^\star}{dp} = -\left(\frac{\partial F}{\partial x}\right)^{-1}\frac{\partial F}{\partial p},
$$

for both JVPs and VJPs. The Newton iterations themselves are never differentiated. The
derivative is valid only at a converged root with a regular Jacobian, so when
`converged` is false or the condition estimate is not finite every tangent and cotangent of
the root is set to NaN ({doc}`../user_guide/differentiation`).

## Shape, field and gradient

With the Frenet-frame coefficients

$$
X_{1s} = 0,\qquad X_{1c} = \frac{\bar\eta}{\kappa},\qquad
Y_{1s} = \frac{s_G s_\psi\,\kappa}{\bar\eta},\qquad Y_{1c} = Y_{1s}\,\sigma,
$$

the elongation of the ellipse in the plane normal to the axis is

$$
e = \frac{p + \sqrt{p^2 - 4q^2}}{2|q|},\qquad
p = X_{1s}^2 + X_{1c}^2 + Y_{1s}^2 + Y_{1c}^2,\qquad q = X_{1s}Y_{1c} - X_{1c}Y_{1s},
$$

and `mean_elongation` is its arclength average. The on-axis field is
$\mathbf B_0 = s_G B_0\,\mathbf t$ and its gradient is

$$
\nabla\mathbf B = \sum_{a,b\in\{t,n,b\}} c_{ab}\,\mathbf e_a\mathbf e_b,
$$

with the first index the derivative direction and, writing $\Lambda = s_\psi B_0^2/|G_0|$ and
a prime for $d/d\varphi$,

$$
\begin{aligned}
c_{tn} &= c_{nt} = s_G B_0\kappa,\qquad c_{tt} = 0,\\
c_{nn} &= \Lambda\left(X_{1c}'Y_{1s} + \iota_N X_{1c}Y_{1c}\right),\qquad
c_{bb} = \Lambda\left(X_{1c}Y_{1s}' - \iota_N X_{1c}Y_{1c}\right),\\
c_{bn} &= \Lambda\left(-s_Gs_\psi\ell'\tau - \iota_N X_{1c}^2\right),\\
c_{nb} &= \Lambda\left(Y_{1c}'Y_{1s} - Y_{1s}'Y_{1c} + s_Gs_\psi\ell'\tau + \iota_N(Y_{1s}^2 + Y_{1c}^2)\right).
\end{aligned}
$$

`grad_B_axis[n, i, j]` $= \partial B_i/\partial x_j$ is this tensor in Cartesian components
(`grad_B_axis_cylindrical` in cylindrical ones), and

$$
L_{\nabla B} = B_0\sqrt{\frac{2}{\nabla\mathbf B : \nabla\mathbf B}}
$$

is the gradient scale length {cite}`landreman2021figures`. In vacuum the tensor is
symmetric and trace-free to spectral accuracy.

## Quasi-isodynamic fields

{func}`nearax.Qic` solves the same equation for a field whose strength on the axis varies,
$B_0(\varphi)$, with contours that close poloidally {cite}`plunk2019direct`:

$$
B = B_0(\varphi)\left[1 + r\,d(\varphi)\cos(\vartheta - \alpha(\varphi))\right],\qquad
\alpha = \iota_N\,a(\varphi) + \pi\left(\tfrac12 - s_Gs_\psi h\right),
$$

where $\vartheta$ is the helical angle and $h$ the helicity of the signed axis normal
({doc}`conventions`). With $\bar d = d/\kappa$, $\bar B = B_{0,0}$ the mean of
$B_0(\varphi)$ and $w = 1 - a'$,

$$
\frac{d\sigma}{d\varphi}
+ \iota_N w\left[\frac{B_0^2}{\bar B^2}\bar d^4 + 1 + \sigma^2\right]
- 2\,\frac{B_0}{\bar B}\bar d^2\left(\frac{I_2}{\bar B} - s_\psi\tau\right)
  \frac{G_0}{B_0} = 0 .
$$

Constant $B_0$, $d = \bar\eta$ and $\alpha = 0$ (so $w = 1$) give the quasisymmetric equation, and
both cases use the same residual and Newton solve. The shape is the ellipse
$X = \bar d$, $Y_s = s_Gs_\psi\bar B/(B_0\bar d)$, $Y_c = Y_s\sigma$ rotated by $\alpha$, so that
$X_{1c}Y_{1s} - X_{1s}Y_{1c} = s_Gs_\psi\bar B/B_0$.

The amplitude is the sum of

$$
d = \kappa\Big[\sum_m \bar d_m\cos(m n_\mathrm{fp}\varphi) + S(\varphi)\Big]
+ \sum_m d_m\sin(m n_\mathrm{fp}\varphi) + k_{SS}\,\frac{B_0'}{B_0},
$$

with $\bar d_m$ = `d_over_curvature`, $d_m$ = `d_svals`, $k_{SS}$ = `k_second_order_SS`, and $S$
the even, periodic spline of degree seven through the values `d_over_curvature_spline`, which are
equally spaced in $\varphi$ from the field maximum to the minimum. The sines and $B_0'$ vanish at
both, as $d$ must where $\kappa$ does. The term in $k_{SS}$ is an empirical shape parameter,
without a published derivation known to us.

Omnigenity asks for $a = y \equiv \varphi - \pi/n_\mathrm{fp}$, which is not periodic. With
$x = n_\mathrm{fp}\,y/\pi$, the ways of closing it are

* `omn_method="non-zone"` {cite}`camachomata2022direct`:
  $a = y - (\pi/n_\mathrm{fp})\,x^{2k+1}$, a small departure at every $\varphi$.
* `omn_method="buffer"` {cite}`plunk2019direct`: $a = y$ except within `delta` of the field
  maximum, where $a = y - \mathrm{sign}(y)(\pi/n_\mathrm{fp})(1 - 2u + 2u^3 - u^4)$ and $u$ is the
  distance from the maximum divided by `delta`.
* `omn_method="non-zone-smoother"` {cite}`camachomata2022direct`: the non-zone label with a second power,
  $a = y - (\pi/n_\mathrm{fp})\,(x^{2k+1} - \nu x^{2p+1})/(1 - \nu)$ with
  $\nu = k(2k+1)/[p(2p+1)]$, so that $a''$ is continuous at the maximum.
* `omn_method="simple-fourier"` {cite}`rodriguez2025near`: the $k$ sine modes
  $a = \sum_{m=1}^{k} \frac{2(-1)^{m+1}}{m\,n_\mathrm{fp}}\binom{2k}{k+m}\binom{2k}{k}^{-1}\sin(m n_\mathrm{fp}y)$,
  which give $a = y + O(y^{2k+1})$ at the minimum. The reference suggests $k = 5$.
* `omn_method="non-zone-fourier"`: the first five sine modes of the non-zone label. It is not
  omnigenous at the minimum, where $a' = 1.02$, 1.06, 1.13 and 1.29 for $k = 1$, 2, 3 and 5
  instead of 1, whereas `"simple-fourier"` has $a' = 1$.
* `omn_method="fourier"`: $a = \sum_m$ `label_svals[m]` $\sin(m n_\mathrm{fp}y)$, with required
  `label_svals` modes that can be optimized (`label_svals` is rejected for the other methods).

The grid is shifted off the curvature zeros, so $\sigma(0) = \sigma_0$ is imposed on the
trigonometric interpolant. The Fourier labels are smooth. The others have a jump in a high
derivative at the maximum or at the buffer edges, so their convergence in $n_\phi$ is algebraic:
repeat the solve on a finer grid.
The field gradient needs a finer grid than $\iota$, because the torsion and $d/\kappa$ vary fast
near the curvature zero at the field maximum. For the one-period configuration of {cite:t}`jorge2022single`, the trace of `grad_B_axis`
(which vanishes for an exact divergence-free field) is 6 % of its largest entry at $n_\phi = 151$,
0.6 % at 301 and 0.06 % at 401, for smooth and non-smooth labels alike. That trace is a
divergence diagnostic rather than a bound on the full gradient error. Compare results on
finer grids to verify gradient accuracy.
The axis must be stellarator symmetric with simple curvature zeros and an integer helicity,
and $d/\kappa$ must keep one sign. A violated condition or a failed solve raises
`ValueError`. Inside `jit`, `grad`, or `vmap`, where nothing can be raised, $\iota$, $\sigma$, and
their derivatives are NaN. Second- and third-order solves (`order="r2"` and `order="r3"`)
are available through `Qic` with prescribed `X2c_vals`, `X2s_vals`, and `p2`
({doc}`second_order`, {doc}`third_order`). See {doc}`vmec` for their boundaries,
{doc}`../user_guide/qi_smooth_methods` for smoothness trade-offs and caveats, and
{doc}`../examples/16_first_order_qi`.

## Reference values

For the QA axis $R = 1 + 0.045\cos3\phi$, $Z = -0.045\sin3\phi$, $\bar\eta = -0.9$,
$n_\phi = 31$: $\iota =$ {{ qa_iota }} and $L =$ {{ qa_axis_length }} m. Sigma, $\iota$,
elongation, field and gradient agree with pyQSC ({doc}`../development/index`).
