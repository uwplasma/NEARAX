"""Search for a practical quasi-isodynamic field at second order and 1 % beta.

A least-squares fit changes the axis and the spline profiles of the field strength, of the
first-order amplitude and of the second-order shaping X2. The targets are a field close to
second-order QI in the lower half of the well, a magnetic well, Mercier stability near the axis and
a shape that can be used at an aspect ratio near 10. All derivatives come from JAX. Needs SciPy.
``examples/20_qi_seed_search.toml`` holds a finished design found with a longer list of targets.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from jax.flatten_util import ravel_pytree
from scipy.constants import mu_0
from scipy.optimize import least_squares

import nearax as nax
from nearax.plotting import plot_b_contours, plot_surface_3d

jax.config.update("jax_enable_x64", True)

RADIUS = 0.094  # minor radius a [m]
RADIUS_RATIO = 12.0  # axis length / (2 pi a), gives a VMEC aspect ratio near 10
BETA = 0.01  # volume average
MINIMUM_IOTA = 0.645  # between the rationals 5/8 and 2/3
MAXIMUM_ELONGATION = 7.0
MAXIMUM_MIRROR_RATIO = 0.2
MERCIER_MARGIN = 0.1  # smallest r^2 DMerc
EVALUATIONS = 200  # with 60 the end point still depends on the start
FIXED = dict(
    nfp=1,
    p2=-BETA / (mu_0 * RADIUS**2),
    omn_method="simple-fourier",
    k_buffer=2,
    inflection_modes=(2, 1),
    nphi=81,
    order="r3",
)
MODES = 1 + np.arange(1, 9) ** 2  # rc and zs are scaled by 1 + m^2
START = dict(
    rc=np.array([0, 0, 0, 0.058, 0, 0, 0, 0]) * MODES,
    zs=np.array([0, -0.289, 0, 0, 0, 0, 0, 0]) * MODES,
    B0_spline=1 + 0.153 * np.cos(np.linspace(0, np.pi, 5)),
    d_over_curvature_spline=np.full(6, 0.523),
    X2c_spline=np.zeros(7),
    X2s_spline=np.zeros(8),
)
STEP = dict(
    rc=0.3, zs=0.3, B0_spline=0.05, d_over_curvature_spline=0.1, X2c_spline=1.0, X2s_spline=1.0
)
RESOLUTION = dict(  # MPOL = 8, NTOR = 32 and 101 surfaces, the lower ones shift the Mercier limits
    ns_array=(15, 31, 101), ftol_array=(1e-10, 1e-12, 1e-12), niter_array=(4000, 8000, 30000)
)
VMEC_INPUT = Path("examples/output/input.qi_seed_search")
FIGURE = Path("examples/output/20_qi_seed_search.png")


def solve(p, nphi=FIXED["nphi"]):
    rc, zs = (jnp.concatenate([jnp.array([c]), p[k] / MODES]) for k, c in (("rc", 1.0), ("zs", 0)))
    knots = p["B0_spline"]
    mean = (knots[0] / 2 + knots[1:-1].sum() + knots[-1] / 2) / (knots.size - 1)
    return nax.Qic(**FIXED | p | dict(rc=rc, zs=zs, B0_spline=knots / mean, nphi=nphi))


def well_and_mercier(s):
    """Well W = a^2 V''/(2 V') in r^2, negative is favourable, and r^2 DMerc near the axis."""
    r2, B0, G, p2 = s.second_order, s.B0, jnp.abs(s.G0), s.inputs.p2
    w = s.geometry.d_varphi_d_phi * 2 * jnp.pi / s.varphi.size
    theta = jnp.linspace(0, 2 * jnp.pi, 64, endpoint=False)[:, None]
    cos, sin = jnp.cos(theta), jnp.sin(theta)
    slope = (s.X1s * cos - s.X1c * sin) ** 2 + (s.Y1s * cos - s.Y1c * sin) ** 2
    current = B0**2 * (r2.beta_1c * sin - r2.beta_1s * cos)
    average = jnp.sum(w / B0**2)
    field = 3 * B0**2 * s.qi.d**2 - 4 * B0 * r2.B20 - mu_0 * p2 * B0**2 * average / jnp.pi
    volume = jnp.sum(w * field / B0**4)

    def integral(f):
        return jnp.sum(w * G / B0**2 * f) * 2 * jnp.pi / theta.size

    q, s1 = 2 * mu_0 * p2, integral(1 / slope)
    well = q * (2 * jnp.pi * G * volume - q * integral(jnp.ones_like(slope) / B0**2)) * s1
    geodesic = integral(current / (B0**2 * slope)) ** 2 - integral(1 / slope) * integral(
        current**2 / (B0**4 * slope)
    )
    return RADIUS**2 * volume / (2 * average), (well + geodesic) / (64 * jnp.pi**6)


def measures(s):
    r2, w = s.second_order, s.geometry.d_varphi_d_phi / jnp.sum(s.geometry.d_varphi_d_phi)
    from_minimum = jnp.abs(s.varphi - jnp.pi / FIXED["nfp"]) * FIXED["nfp"] / jnp.pi
    lower_half = 1 / (1 + jnp.exp((from_minimum - 0.6) / 0.04))
    deviation = nax.qi_second_order_diagnostics(s).B2c_qi_deviation
    well, mercier = well_and_mercier(s)
    squares = r2.X20**2 + r2.Y20**2 + r2.Z20**2
    squares += sum(getattr(r2, f"{x}2{c}") ** 2 for x in "XYZ" for c in "cs") / 2
    return dict(
        radius_ratio=s.geometry.axis_length / (2 * jnp.pi * RADIUS),
        iota=s.iota,
        well=well,
        mercier=mercier,
        mirror=(s.B0.max() - s.B0.min()) / (s.B0.max() + s.B0.min()),
        shaping=RADIUS * jnp.sqrt(jnp.sum(w * squares)),
        deviation=RADIUS**2 * lower_half * deviation,
        elongation=s.elongation,
        a_over_r_sing=RADIUS * nax.singularity_diagnostics(s).inv_r_singularity_vs_varphi,
        B20=RADIUS**2 * (r2.B20 - jnp.sum(w * r2.B20)) / (s.B0.max() - s.B0.min()),
        third=RADIUS**2 * s.third_order.flux_constraint_coefficient,
        gradient_length=s.L_grad_B * 2 * jnp.pi / s.geometry.axis_length,
        axis_R=s.R0,
        rise=jnp.sign(s.varphi - jnp.pi / FIXED["nfp"]) * (s.geometry.d_d_varphi @ s.B0),
    ), jnp.sqrt(w)


def residuals(x):
    p = unravel(x)
    s = solve(p)
    m, w = measures(s)
    relu = jax.nn.relu  # zero while a limit is met
    numbers = jnp.array(
        [
            (m["radius_ratio"] - RADIUS_RATIO) / 0.1,
            relu(MINIMUM_IOTA - jnp.abs(m["iota"])) / 0.03,
            relu(m["well"] + 0.002) / 0.004,
            relu(MERCIER_MARGIN - m["mercier"]) / 0.02,
            relu(m["mirror"] - MAXIMUM_MIRROR_RATIO) / 0.01,
            relu(0.13 - m["mirror"]) / 0.01,
            relu(m["shaping"] - 0.32) / 0.03,
        ]
    )
    profiles = [
        m["deviation"] / 0.004,
        relu(m["elongation"] - MAXIMUM_ELONGATION) / 0.35,
        relu(m["a_over_r_sing"] - 0.7) / 0.025,
        relu(jnp.abs(m["B20"]) - 0.1) / 0.015,
        relu(jnp.abs(m["third"]) - 0.1) / 0.01,
        relu(0.27 - m["gradient_length"]) / 0.01,
        relu(0.35 - m["axis_R"]) / 0.015,
        relu(0.02 - m["rise"]) / 0.01,
    ]
    smooth = [0.02 * p["rc"], 0.02 * p["zs"], 0.01 * p["X2c_spline"], 0.01 * p["X2s_spline"]]
    smooth += [0.05 * jnp.diff(p["d_over_curvature_spline"], 2), 0.3 * jnp.diff(p["B0_spline"], 3)]
    return jnp.concatenate([numbers, *(w * v for v in profiles), *smooth])


x0, unravel = ravel_pytree({k: jnp.asarray(v) for k, v in START.items()})
scale = ravel_pytree({k: jnp.full(np.size(v), STEP[k]) for k, v in START.items()})[0]
print(f"{x0.size} parameters, starting cost {0.5 * jnp.sum(residuals(x0) ** 2):.1f}")
fit = least_squares(
    jax.jit(residuals),
    x0,
    jax.jit(jax.jacfwd(residuals)),
    x_scale=np.asarray(scale),
    max_nfev=EVALUATIONS,
    ftol=1e-8,
)
print(f"{fit.nfev} evaluations, final cost {fit.cost:.3f}")

solution = solve(unravel(jnp.asarray(fit.x)), nphi=151)
found = measures(solution)[0]
print(f"R / a                         {float(found['radius_ratio']):.2f}")
print(f"iota                          {float(found['iota']):.4f}")
print(f"beta                          {-float(solution.inputs.p2) * RADIUS**2 * mu_0:.4f}")
print(f"well (negative is favourable) {float(found['well']):.4f}")
print(f"r^2 DMerc near the axis       {float(found['mercier']):.4f}")
print(f"mirror ratio                  {float(found['mirror']):.3f}")
print(f"largest elongation            {float(found['elongation'].max()):.2f}")
print(f"r_sing / a                    {1 / float(found['a_over_r_sing'].max()):.2f}")
print(f"QI deviation, lower half well {float(jnp.abs(found['deviation']).max()):.4f} T")
export = nax.to_vmec(
    solution, VMEC_INPUT, r=RADIUS, ntheta=40, mpol=7, ntor=32, ntor_max=32, parameters=RESOLUTION
)
print("VMEC input:", export.path)

figure = plt.figure(figsize=(10.5, 4.2))
plot_surface_3d(solution, radius=RADIUS, ax=figure.add_subplot(121, projection="3d"))
plot_b_contours(solution, radius=RADIUS, ax=figure.add_subplot(122))
figure.savefig(FIGURE, dpi=180, bbox_inches="tight")
print("saved:", FIGURE)
