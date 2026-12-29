# First solve

The first-order quasi-axisymmetric example of {cite:t}`landreman2019numerical` has a
three-period axis $R = 1 + 0.045\cos 3\phi$, $Z = -0.045\sin 3\phi$ and $\bar\eta = -0.9$.

```python
import jax
jax.config.update("jax_enable_x64", True)
import nearax as nax

solution = nax.Qsc(rc=[1.0, 0.045], zs=[0.0, -0.045], nfp=3, etabar=-0.9, nphi=31)

print(solution.iota)                      # 0.41830690943387
print(solution.axis_length)               # 6.340238817434 m
print(solution.root_report.converged)     # True
print(solution.root_report.residual_norm) # sigma-equation residual
```

The run gives $\iota =$ {{ qa_iota }} and axis length {{ qa_axis_length }} m after
{{ qa_newton_iterations }} Newton iterations, with residual {{ qa_sigma_residual }}.

`Qsc` is a pyQSC-style shortcut for {func}`nearax.solve`, which takes an explicit
{class}`nearax.Axis`:

```python
axis = nax.Axis(rc=[1.0, 0.045], zs=[0.0, -0.045], nfp=3)
solution = nax.solve(axis=axis, etabar=-0.9, nphi=31)
```

Twenty published quasisymmetric configurations are also bundled through
`Qsc.from_paper`, for example `nax.Qsc.from_paper("precise QA", nphi=61)`.

## Second order, diagnostics, and plotting

```python
solution = nax.Qsc.from_paper("r2 section 5.1", order="r2", nphi=61)

solution.linear_report.converged   # second-order linear solve
solution.B20_variation             # max(B20) - min(B20)  [T/m^2]
solution.r_singularity             # first singularity of the near-axis map [m]
solution.DMerc_times_r2            # Mercier criterion (zero here: vacuum)
solution.grad_grad_B_axis.shape    # (61, 3, 3, 3)

from nearax.plotting import plot_surface_3d
figure, ax = plot_surface_3d(solution, radius=0.1)
```

## Quasi-isodynamic solve

{func}`nearax.Qic` constructs stellarator-symmetric quasi-isodynamic configurations
(`order="r1"`, `"r2"`, or `"r3"`) with varying $B_0(\varphi)$ and smooth global field-line
labels ({doc}`../user_guide/qi_smooth_methods`):

```python
qi = nax.Qic(
    rc=[1.0, 0.0, -0.2],
    zs=[0.0, 0.0, 0.35],
    nfp=1,
    B0_vals=[1.0, 0.1],
    d_svals=[0.0, 1.08, 0.26, 0.46],
    omn_method="simple-fourier",
    k_buffer=5,
    nphi=181,
)
print(float(qi.iota), float(qi.elongation.max()))  # 0.5882, 5.10
```

Pass `order="r3"` to `Qsc` or `Qic` when exporting finite-radius VMEC/VMEX boundaries for
$O(r^3)$ flux-surface consistency ({doc}`../theory/third_order`). Always check
`root_report.converged` (and `linear_report.converged` at `order >= 2`) before using a result.
Continue with {doc}`../user_guide/solutions` and the {doc}`../examples/index`.
