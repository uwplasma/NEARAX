"""Second-order equations (Landreman and Sengupta 2019, appendix A.2) for varying B0 and X1s.

``second_order_qs.npz`` holds quasisymmetric arrays computed before the equations were
written as one residual. ``second_order_qi.npz`` holds three quasi-isodynamic cases at
201 points from a separate NumPy solver of the same appendix: two field-period counts,
with pressure, current and both (first order included; solved coefficients at every tenth
point). ``second_order_residuals`` evaluates the same equations as the solver, so the
independent checks are these stored arrays and the manufactured case typed out below.
"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import nearax as nax
from nearax.second_order import (
    MU0,
    _linear_system,
    _matrix,
    _prepare_second_order,
    _solve_given_X2,
    solve_second_order,
)
from nearax.spectral import differentiation_matrix

DATA = Path(__file__).parents[1] / "data"
FINITE = dict(rc=(1.0, 0.09), zs=(0.0, -0.09), nfp=2, etabar=0.95, B2c=-0.7, I2=0.9, p2=-6e5)
QS_CASES = {
    "qa": dict(rc=(1.0, 0.155, 0.0102), zs=(0.0, 0.154, 0.0111), nfp=2, etabar=0.64, B2c=-0.00322),
    "qh": dict(
        rc=(1.0, 0.17, 0.01804, 0.001409, 5.877e-5),
        zs=(0.0, 0.1581, 0.01820, 0.001548, 7.772e-5),
        nfp=4,
        etabar=1.569,
        B2c=0.1348,
    ),
    "finite": FINITE,
    "signs": FINITE | dict(B0=1.7, B2s=0.3, sigma0=0.1, sG=-1, spsi=-1),
}


def load(name, digest):
    path = DATA / name
    assert sha256(path.read_bytes()).hexdigest() == digest
    return np.load(path)


def assert_matrix_is_the_jacobian(solution):
    """The matrix built from pointwise coefficients against ``jax.jacfwd`` of the residual."""
    e = _prepare_second_order(solution)
    zero = jnp.zeros_like(e.X1c)
    jacobian = jax.jacfwd(lambda u: _linear_system(e, u, zero, zero)[0])(jnp.tile(zero, 2))
    np.testing.assert_allclose(_matrix(e), jacobian, rtol=0, atol=1e-13 * np.abs(jacobian).max())


def first_order(*, nfp, dvp, B0, G0, Bbar, sG, I2, p2, **fields):
    """The first-order quantities the second order reads, on a given grid."""
    D = differentiation_matrix(dvp.size, period=2 * np.pi / nfp) / dvp[:, None]
    geometry = SimpleNamespace(
        samples=SimpleNamespace(phi=jnp.zeros(1)),
        d_d_varphi=D,
        d_varphi_d_phi=dvp,
        abs_G0_over_B0=jnp.abs(G0) / B0,
        curvature=fields.pop("curvature"),
        torsion=fields.pop("torsion"),
    )
    inputs = SimpleNamespace(
        B0=jnp.abs(Bbar), spsi=jnp.sign(Bbar), sG=sG, I2=I2, p2=p2, axis=SimpleNamespace(nfp=nfp)
    )
    qi = SimpleNamespace(B0=B0)
    return SimpleNamespace(inputs=inputs, geometry=geometry, qi=qi, G0=G0, **fields)


def manufactured(p2=-4e5, ripple=0.15, tilt=0.3, shaping=0.2, n=15):
    """Smooth fields with varying B0 and nonzero X1s, obeying (A21); not an equilibrium."""
    nfp, sG, Bbar = 2, -1, -1.3
    phi = jnp.arange(n) * (2 * np.pi / nfp / n)
    c, s = jnp.cos(nfp * phi), jnp.sin(nfp * phi)
    B0 = 1.3 * (1 + ripple * c)
    X1c = 0.8 + 0.1 * c + 0.05 * s
    X1s = tilt * s + 0.1 * c
    Y1c = 0.4 * s - 0.2
    fields = dict(
        curvature=1.1 + 0.2 * c,
        torsion=0.3 - 0.1 * c,
        X1c=X1c,
        X1s=X1s,
        Y1c=Y1c,
        Y1s=(sG * Bbar / B0 + X1s * Y1c) / X1c,
        iota=0.41,
        iotaN=0.63,
    )
    grid = dict(nfp=nfp, sG=sG, Bbar=Bbar, dvp=1 + 0.2 * c, G0=-1.4, I2=0.7, p2=p2)
    X2s = shaping * s + 0.05 * c
    X2c = 0.1 + shaping * c - 0.05 * s
    return first_order(B0=B0, **grid, **fields), X2s, X2c


def test_quasisymmetric_arrays_are_unchanged():
    base = load(
        "second_order_qs.npz", "fe119cd85b06c3ec105638fb96b3acf1f01880201f0080a21022e86042cb38b4"
    )
    names = "X20 X2s X2c Y20 Y2s Y2c Z20 Z2s Z2c B20".split()
    for case, parameters in QS_CASES.items():
        solution = nax.Qsc(**parameters, nphi=15, order="r2")
        optimal = nax.optimize_B2c(solution).B2c_optimal
        values = [getattr(solution, name) for name in names]
        values += [solution.beta_1s, solution.G2, optimal]
        expected_values = [*base[f"{case}/arrays"], *base[f"{case}/scalars"]]
        labels = [*names, "beta_1s", "G2", "B2c_optimal"]
        for name, value, expected in zip(labels, values, expected_values, strict=True):
            scale = max(1.0, np.abs(expected).max())
            np.testing.assert_allclose(
                value, expected, rtol=0, atol=1e-12 * scale, err_msg=f"{case} {name}"
            )
        assert solution.beta_1s.ndim == 0  # one number in quasisymmetry
        assert nax.second_order_residuals(solution).maximum_absolute < 1e-11
        assert_matrix_is_the_jacobian(solution)


def test_manufactured_varying_B0_and_X1s_satisfies_every_equation():
    """(A27)-(A52) as printed, with FFT derivatives, on the solved coefficients."""
    fields, X2s, X2c = manufactured()
    assert_matrix_is_the_jacobian(fields)
    r2, report, beta_1_report = _solve_given_X2(fields, X2s, X2c)
    assert report.converged and beta_1_report.converged
    inputs, geometry = fields.inputs, fields.geometry
    n, nfp, dvp = X2s.size, inputs.axis.nfp, geometry.d_varphi_d_phi

    def d(f):
        return np.fft.ifft(1j * nfp * np.fft.fftfreq(n, 1 / n) * np.fft.fft(f)).real / dvp

    B0, G0, I2, p2, sG = fields.qi.B0, fields.G0, inputs.I2, inputs.p2, inputs.sG
    Bbar, lp = inputs.spsi * inputs.B0, geometry.abs_G0_over_B0
    k, tau, iN = geometry.curvature, geometry.torsion, fields.iotaN
    X1s, X1c, Y1s, Y1c = fields.X1s, fields.X1c, fields.Y1s, fields.Y1c
    X20, Y20, Y2s, Y2c, Z20, Z2s, Z2c, B20, B2s, B2c, b0, b1c, b1s, G2 = (
        np.asarray(r2[name])
        for name in "X20 Y20 Y2s Y2c Z20 Z2s Z2c B20 B2s B2c beta_0 beta_1c beta_1s G2".split()
    )
    mean = np.mean(dvp / B0**2) / np.mean(dvp)
    V1 = X1s**2 + X1c**2 + Y1s**2 + Y1c**2
    V2 = 2 * (X1s * X1c + Y1s * Y1c)
    V3 = X1c**2 - X1s**2 + Y1c**2 - Y1s**2
    qs = d(X1s) - iN * X1c - Y1s * tau * lp
    qc = d(X1c) + iN * X1s - Y1c * tau * lp
    rs = d(Y1s) - iN * Y1c + X1s * tau * lp
    rc = d(Y1c) + iN * Y1s + X1c * tau * lp
    B1s, B1c = k * X1s * B0, k * X1c * B0

    def harmonic(dZ, G_term, B1_term, X_term, q_term):
        bracket = -(G0**2) * G_term / B0**3 + B1_term - X_term * (k * lp) ** 2 - q_term
        return (dZ - bracket / lp) / (k * lp)

    fX0 = (
        d(X20) - tau * lp * Y20 + k * lp * Z20 - 4 * G0 / Bbar * (Y2c * Z2s - Y2s * Z2c)
        - I2 / Bbar * (k / 2 * (X1s * Y1s + X1c * Y1c) - 2 * Y20) * lp
        - b0 * k / 2 * lp * (X1s * Y1c - X1c * Y1s) - lp / 2 * (b1c * Y1s - b1s * Y1c)
    )  # fmt: skip
    fXs = (
        d(X2s) - 2 * iN * X2c - tau * lp * Y2s + k * lp * Z2s
        - 4 * G0 / Bbar * (-Y20 * Z2c + Y2c * Z20)
        - I2 / Bbar * (k / 2 * (X1s * Y1c + X1c * Y1s) - 2 * Y2s) * lp
        - b0 * lp * (-2 * Y2c + k / 2 * (X1c * Y1c - X1s * Y1s))
        - lp / 2 * (b1s * Y1s - b1c * Y1c)
    )  # fmt: skip
    fXc = (
        d(X2c) + 2 * iN * X2s - tau * lp * Y2c + k * lp * Z2c
        - 4 * G0 / Bbar * (Y20 * Z2s - Y2s * Z20)
        - I2 / Bbar * (k / 2 * (X1c * Y1c - X1s * Y1s) - 2 * Y2c) * lp
        - b0 * lp * (2 * Y2s - k / 2 * (X1c * Y1s + X1s * Y1c))
        - lp / 2 * (b1c * Y1s + b1s * Y1c)
    )  # fmt: skip
    fY0 = (
        d(Y20) + tau * lp * X20 - 4 * G0 / Bbar * (X2s * Z2c - X2c * Z2s)
        - I2 / Bbar * (-k / 2 * (X1s**2 + X1c**2) + 2 * X20) * lp
        - lp / 2 * (b1s * X1c - b1c * X1s)
    )  # fmt: skip
    fYs = (
        d(Y2s) - 2 * iN * Y2c + tau * lp * X2s - 4 * G0 / Bbar * (X20 * Z2c - X2c * Z20)
        - I2 / Bbar * (-k * X1s * X1c + 2 * X2s) * lp
        - b0 * lp * (2 * X2c + k / 2 * (X1s**2 - X1c**2)) - lp / 2 * (b1c * X1c - b1s * X1s)
    )  # fmt: skip
    fYc = (
        d(Y2c) + 2 * iN * Y2s + tau * lp * X2c - 4 * G0 / Bbar * (X2s * Z20 - X20 * Z2s)
        - I2 / Bbar * (k / 2 * (X1s**2 - X1c**2) + 2 * X2c) * lp
        - b0 * lp * (-2 * X2s + k * X1s * X1c) + lp / 2 * (b1c * X1s + b1s * X1c)
    )  # fmt: skip
    pressure = 4 * MU0 * p2 * G0 / (Bbar * B0**3)
    equations = {
        "A27": b0 * Bbar * lp / (2 * G0) - d(V1) / (8 * lp) - Z20,
        "A28": -(d(V2) - 2 * iN * V3) / (8 * lp) - Z2s,
        "A29": -(d(V3) + 2 * iN * V2) / (8 * lp) - Z2c,
        "A32": sG * Bbar / (2 * B0) * X1s * k
        - X1s * Y2s
        - X1c * Y2c
        + X1c * Y20
        + X2s * Y1s
        + X2c * Y1c
        - X20 * Y1c,
        "A33": sG * Bbar / (2 * B0) * X1c * k
        - X1s * Y2c
        + X1c * Y2s
        - X1s * Y20
        + X2c * Y1s
        - X2s * Y1c
        + X20 * Y1s,
        "A34": harmonic(
            d(Z20),
            B20,
            3 * G0**2 * (B1c**2 + B1s**2) / (4 * B0**4) + G0 * (G2 + fields.iota * I2) / B0**2,
            (X1c**2 + X1s**2) / 4,
            (qc**2 + qs**2 + rc**2 + rs**2) / 4,
        )
        - X20,
        "A35": harmonic(
            d(Z2s) - 2 * iN * Z2c,
            B2s,
            3 * G0**2 * B1c * B1s / (2 * B0**4),
            X1c * X1s / 2,
            (qc * qs + rc * rs) / 2,
        )
        - X2s,
        "A36": harmonic(
            d(Z2c) + 2 * iN * Z2s,
            B2c,
            3 * G0**2 * (B1c**2 - B1s**2) / (4 * B0**4),
            (X1c**2 - X1s**2) / 4,
            (qc**2 - qs**2 + rc**2 - rs**2) / 4,
        )
        - X2c,
        "A41": -X1s * fX0 + X1c * fXs - X1s * fXc - Y1s * fY0 + Y1c * fYs - Y1s * fYc,
        "A42": -X1c * fX0 + X1s * fXs + X1c * fXc - Y1c * fY0 + Y1s * fYs + Y1c * fYc,
        "A50": G2 + fields.iota * I2 + MU0 * p2 * G0 * mean,
        "A51": d(b0) - 2 * MU0 * p2 * G0 / Bbar * (1 / B0**2 - mean),
        "A52c": d(b1c) + iN * b1s + pressure * B1c,
        "A52s": d(b1s) - iN * b1c + pressure * B1s,
    }
    for name, residual in equations.items():
        assert np.abs(residual).max() < 1e-11, f"({name}) {np.abs(residual).max():.1e}"


def test_reference_quasi_isodynamic_cases():
    data = load(
        "second_order_qi.npz", "303f69e4cb22281b1b82e7492564671d84e43b5bc30ce42df50a1f31b3437a86"
    )
    cases = sorted({key.split("/")[0] for key in data.files})
    assert len(cases) == 3
    for case in cases:
        B0, d_l_d_phi, curvature, torsion, X1c, X1s, Y1c, Y1s, X2c, X2s = data[f"{case}/inputs"]
        nfp, G0, Bbar, sG, iota, iotaN, I2, p2, G2 = data[f"{case}/scalars"]
        fields = first_order(
            nfp=int(nfp),
            dvp=B0 * d_l_d_phi / abs(G0),
            B0=B0,
            G0=G0,
            Bbar=Bbar,
            sG=sG,
            I2=I2,
            p2=p2,
            curvature=curvature,
            torsion=torsion,
            X1c=X1c,
            X1s=X1s,
            Y1c=Y1c,
            Y1s=Y1s,
            iota=iota,
            iotaN=iotaN,
        )
        assert_matrix_is_the_jacobian(fields)
        r2, report, beta_1_report = _solve_given_X2(fields, X2s, X2c)
        assert report.converged and beta_1_report.converged, case
        np.testing.assert_allclose(r2["G2"], G2, rtol=1e-12)
        names = "X20 Y20 Y2c Y2s Z20 Z2c Z2s B20 B2c B2s beta_0 beta_1c beta_1s".split()
        for name, expected in zip(names, data[f"{case}/outputs"], strict=True):
            scale = max(1.0, np.abs(expected).max())
            np.testing.assert_allclose(
                r2[name][::10], expected, rtol=0, atol=2e-10 * scale, err_msg=f"{case} {name}"
            )


def quasisymmetric_objective(x):
    etabar, p2, B2c, B0 = x
    solution = nax.Qsc(**(FINITE | dict(etabar=etabar, p2=p2, B2c=B2c, B0=B0)), nphi=15, order=2)
    return jnp.mean(solution.B20**2) + jnp.mean(solution.Y2s * solution.X20) + solution.beta_1s


def given_X2_objective(x):
    p2, ripple, tilt, shaping = x
    r2 = _solve_given_X2(*manufactured(p2=p2, ripple=ripple, tilt=tilt, shaping=shaping))[0]
    return sum(jnp.mean(r2[name] ** 2) for name in ("X20", "Y2c", "B20", "B2s", "beta_1c"))


@pytest.mark.parametrize(
    ("objective", "point", "step"),
    [
        (quasisymmetric_objective, (0.95, -6e5, -0.7, 1.0), (1e-5, 10.0, 1e-5, 1e-5)),
        (given_X2_objective, (-4e5, 0.15, 0.3, 0.2), (10.0, 1e-5, 1e-5, 1e-5)),
    ],
    ids=["B2-given", "X2-given"],
)
def test_gradients_match_finite_differences(objective, point, step):
    point, step = jnp.asarray(point), jnp.asarray(step)
    value = jax.jit(objective)
    finite_difference = [
        (value(point + h) - value(point - h)) / (2 * h.sum()) for h in jnp.diag(step)
    ]
    for derivative in (jax.jacfwd, jax.jacrev):
        np.testing.assert_allclose(
            jax.jit(derivative(objective))(point) * step,
            jnp.asarray(finite_difference) * step,
            rtol=1e-5,
        )
    points = jnp.stack((point, point + step))
    np.testing.assert_allclose(
        jax.jit(jax.vmap(objective))(points), [value(p) for p in points], rtol=1e-12
    )


def test_qic_second_and_third_order_equations_symmetry_and_diagnostics():
    """Qic r2/r3 satisfies A.2 and flux equations, finite-p2 parity, and field-jet checks."""

    from nearax.spectral import fourier_interpolate

    base = dict(
        rc=(1.0, 0.0, -0.2, 0.0),
        zs=(0.0, 0.0, 0.35, 0.0),
        nfp=1,
        B0_vals=(1.2, 0.15, 0.02),
        d_over_curvature=(0.6, 0.05),
        omn_method="simple-fourier",
        k_buffer=3,
        p2=-2e5,
        I2=0.25,
        X2c_vals=(0.0, 0.05, -0.02),
        X2s_vals=(0.04, 0.03),
        nphi=101,
    )
    q1 = nax.Qic(**base, order="r1")
    q2 = nax.Qic(**base, order="r2")
    q3 = nax.Qic(**base, order="r3", diagnostics=True)

    # Sequential upgrade matches integrated Qic(..., order="r3").
    q3_seq = nax.solve_third_order(solve_second_order(q1))
    assert q3.order == "r3" and q3_seq.order == "r3"
    np.testing.assert_allclose(q3.B20, q3_seq.B20, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        q3.flux_constraint_coefficient, q3_seq.flux_constraint_coefficient, rtol=1e-13, atol=1e-13
    )

    assert bool(q2.linear_report.converged) and bool(q2.beta_1_report.converged)
    assert float(nax.second_order_residuals(q2).maximum_absolute) < 1e-11

    # X2c (odd sine series) and X2s (even cosine series) match their prescribed Fourier expansions.
    x2c_modes = q2.nfp * jnp.arange(len(base["X2c_vals"]))
    x2s_modes = q2.nfp * jnp.arange(len(base["X2s_vals"]))
    np.testing.assert_allclose(
        q2.X2c,
        jnp.sin(q2.varphi[:, None] * x2c_modes) @ jnp.asarray(base["X2c_vals"]),
        atol=1e-14,
        rtol=1e-14,
    )
    np.testing.assert_allclose(
        q2.X2s,
        jnp.cos(q2.varphi[:, None] * x2s_modes) @ jnp.asarray(base["X2s_vals"]),
        atol=1e-14,
        rtol=1e-14,
    )
    assert float(q3.flux_constraint_residual) < 1e-12
    assert float(q3.consistency_error) < 1e-12
    assert float(jnp.max(jnp.abs(q3.X3s1))) > 1e-3
    np.testing.assert_allclose(q3.X3s1, q3.X1s * q3.flux_constraint_coefficient, atol=1e-14)
    np.testing.assert_allclose(q3.X3c1, q3.X1c * q3.flux_constraint_coefficient, atol=1e-14)

    # Surface displacement difference (r3 - r2) / r^3 reproduces X3c1, X3s1, Y3c1, Y3s1 exactly.
    from nearax.vmec import frenet_displacements

    r_check = 0.02
    theta_check = jnp.linspace(0.0, 2 * jnp.pi, 16, endpoint=False)[:, None]
    X_r2, Y_r2, Z_r2 = frenet_displacements(q2, r_check, theta_check, q3.phi[None, :])
    X_r3, Y_r3, Z_r3 = frenet_displacements(q3, r_check, theta_check, q3.phi[None, :])
    v = theta_check + q3.helicity * q3.nfp * q3.varphi[None, :]
    np.testing.assert_allclose(
        (X_r3 - X_r2) / r_check**3,
        q3.X3c1[None, :] * jnp.cos(v) + q3.X3s1[None, :] * jnp.sin(v),
        atol=1e-12,
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        (Y_r3 - Y_r2) / r_check**3,
        q3.Y3c1[None, :] * jnp.cos(v) + q3.Y3s1[None, :] * jnp.sin(v),
        atol=1e-12,
        rtol=1e-12,
    )
    np.testing.assert_allclose(Z_r3 - Z_r2, 0.0, atol=1e-14)

    # Shifted-grid beta_0(phi=0) = 0 preserves exact stellarator symmetry at finite p2.
    period = 2 * np.pi / q2.nfp
    phi0 = q2.phi[0]
    assert abs(float(fourier_interpolate(q2.beta_0, -phi0, period=period))) < 1e-14
    xs = jnp.asarray((0.3, 0.7, 1.2))
    vp = fourier_interpolate(q2.beta_0, xs - phi0, period=period)
    vm = fourier_interpolate(q2.beta_0, -xs - phi0, period=period)
    np.testing.assert_allclose(vp, -vm, atol=1e-12)
    assert not bool(q2.lasym) and not bool(q3.lasym)

    b2 = nax.vmec_boundary(q2, 0.02, ntheta=24, mpol=6, ntor=8)
    b3 = nax.vmec_boundary(q3, 0.02, ntheta=24, mpol=6, ntor=8)
    assert float(jnp.max(jnp.abs(b2.RBS))) < 1e-13
    assert float(jnp.max(jnp.abs(b2.ZBC))) < 1e-13
    assert float(jnp.max(jnp.abs(b3.RBS))) < 1e-13
    assert float(jnp.max(jnp.abs(b3.ZBC))) < 1e-13
    assert float(jnp.max(jnp.abs(b3.R - b2.R))) > 1e-7

    # Diagnostics: field_jet and singularity work; QS-only Mercier and optimize_B2c refuse cleanly.
    fj = q3.field_jet
    assert float(fj.maximum_field_error) < 1e-14
    assert float(fj.maximum_gradient_error) < 1e-11
    assert float(fj.maximum_divergence) < 1e-11
    assert float(q3.r_singularity) > 0.1
    with pytest.raises(NotImplementedError, match="quasisymmetric"):
        nax.mercier_diagnostics(q2)
    with pytest.raises(ValueError, match="quasisymmetric"):
        nax.optimize_B2c(q2)

    # Vacuum (p2 = I2 = 0) Hessian is symmetric in field and derivative indices (curl B = 0).
    q_vac = nax.Qic(**(base | {"p2": 0.0, "I2": 0.0}), order="r2")
    hess = q_vac.grad_grad_B_axis
    assert float(jnp.max(jnp.abs(hess - jnp.swapaxes(hess, 1, 2)))) < 1e-9

    # Theta-averaged Jacobian residual scales as O(r^3) at r2 and O(r^5) at r3 (tests X3s1/X3c1/Y3).
    def theta_avg_jacobian_residual(sol, r):
        g = sol.geometry
        D, lp, kappa, tau = g.d_d_varphi, g.abs_G0_over_B0, g.curvature, g.torsion
        B0, Bbar, G0 = sol.qi.B0, sol.inputs.spsi * sol.inputs.B0, sol.G0
        r2d, r3d = sol.second_order, sol.third_order
        th = jnp.linspace(0.0, 2 * jnp.pi, 16, endpoint=False)[:, None]
        c1, s1, c2, s2 = jnp.cos(th), jnp.sin(th), jnp.cos(2 * th), jnp.sin(2 * th)
        X1 = sol.X1c * c1 + sol.X1s * s1
        Y1 = sol.Y1c * c1 + sol.Y1s * s1
        X2 = r2d.X20 + r2d.X2c * c2 + r2d.X2s * s2
        Y2 = r2d.Y20 + r2d.Y2c * c2 + r2d.Y2s * s2
        Z2 = r2d.Z20 + r2d.Z2c * c2 + r2d.Z2s * s2
        X3c1 = jnp.zeros_like(sol.X1c) if r3d is None else r3d.X3c1
        X3s1 = jnp.zeros_like(sol.X1c) if r3d is None else r3d.X3s1
        Y3c1 = jnp.zeros_like(sol.X1c) if r3d is None else r3d.Y3c1
        Y3s1 = jnp.zeros_like(sol.X1c) if r3d is None else r3d.Y3s1
        X3, Y3 = X3c1 * c1 + X3s1 * s1, Y3c1 * c1 + Y3s1 * s1
        X = r * X1 + r**2 * X2 + r**3 * X3
        Y = r * Y1 + r**2 * Y2 + r**3 * Y3
        Z = r**2 * Z2
        dX_dr = X1 + 2 * r * X2 + 3 * r**2 * X3
        dY_dr = Y1 + 2 * r * Y2 + 3 * r**2 * Y3
        dZ_dr = 2 * r * Z2
        dX_dth = (
            r * (-sol.X1c * s1 + sol.X1s * c1)
            + r**2 * (-2 * r2d.X2c * s2 + 2 * r2d.X2s * c2)
            + r**3 * (-X3c1 * s1 + X3s1 * c1)
        )
        dY_dth = (
            r * (-sol.Y1c * s1 + sol.Y1s * c1)
            + r**2 * (-2 * r2d.Y2c * s2 + 2 * r2d.Y2s * c2)
            + r**3 * (-Y3c1 * s1 + Y3s1 * c1)
        )
        dZ_dth = r**2 * (-2 * r2d.Z2c * s2 + 2 * r2d.Z2s * c2)
        dX_dp = (
            r * (D @ sol.X1c * c1 + D @ sol.X1s * s1)
            + r**2 * (D @ r2d.X20 + D @ r2d.X2c * c2 + D @ r2d.X2s * s2)
            + r**3 * (D @ X3c1 * c1 + D @ X3s1 * s1)
        )
        dY_dp = (
            r * (D @ sol.Y1c * c1 + D @ sol.Y1s * s1)
            + r**2 * (D @ r2d.Y20 + D @ r2d.Y2c * c2 + D @ r2d.Y2s * s2)
            + r**3 * (D @ Y3c1 * c1 + D @ Y3s1 * s1)
        )
        dZ_dp = r**2 * (D @ r2d.Z20 + D @ r2d.Z2c * c2 + D @ r2d.Z2s * s2)
        rt = lp + dZ_dp - lp * kappa * X
        rn = dX_dp + lp * kappa * Z - lp * tau * Y
        rb = dY_dp + lp * tau * X
        geom_vol = (
            (dX_dr * dY_dth - dY_dr * dX_dth) * rt
            + (dY_dr * dZ_dth - dZ_dr * dY_dth) * rn
            + (dZ_dr * dX_dth - dX_dr * dZ_dth) * rb
        ) / Bbar
        B = B0 + r * B0 * kappa * X1 + r**2 * (r2d.B20 + r2d.B2c * c2 + r2d.B2s * s2)
        boozer_vol = r * (G0 + r**2 * (r2d.G2 + sol.iota * sol.inputs.I2)) / B**2
        return float(jnp.max(jnp.abs(jnp.mean(geom_vol - boozer_vol, axis=0))))

    err_r2_big = theta_avg_jacobian_residual(q2, 0.02)
    err_r2_small = theta_avg_jacobian_residual(q2, 0.01)
    err_r3_big = theta_avg_jacobian_residual(q3, 0.02)
    err_r3_small = theta_avg_jacobian_residual(q3, 0.01)
    assert 2.9 < np.log2(err_r2_big / err_r2_small) < 3.1
    assert 4.9 < np.log2(err_r3_big / err_r3_small) < 5.1
    assert err_r3_small < 1e-2 * err_r2_small


@pytest.mark.parametrize("sG", (1, -1))
@pytest.mark.parametrize("spsi", (1, -1))
def test_qic_third_order_consistency_all_signs(sG, spsi):
    """Generalized Q_QI and B0_cancel agree with the parent Jacobian for all (sG, spsi)."""

    sol = nax.Qic(
        rc=(1.0, 0.0, -0.2, 0.0),
        zs=(0.0, 0.0, 0.35, 0.0),
        nfp=1,
        B0_vals=(1.2, 0.15),
        d_over_curvature=(0.6, 0.05),
        omn_method="simple-fourier",
        k_buffer=3,
        p2=-2e5,
        I2=0.2,
        sigma0=0.1,
        X2c_vals=(0.0, 0.04),
        X2s_vals=(0.03, -0.02),
        sG=sG,
        spsi=spsi,
        order="r3",
        nphi=91,
    )
    assert float(sol.flux_constraint_residual) < 1e-12
    assert float(sol.consistency_error) < 1e-12


def test_qic_r3_gradients_and_vmap():
    """Qic r2/r3 supports jacfwd, jacrev, and vmap matching central finite differences."""

    def objective(params):
        p2, x2c1, x2s0 = params
        sol = nax.Qic(
            rc=(1.0, 0.0, -0.2, 0.0),
            zs=(0.0, 0.0, 0.35, 0.0),
            nfp=1,
            B0_vals=(1.1, 0.12),
            d_over_curvature=(0.6, 0.04),
            omn_method="simple-fourier",
            k_buffer=2,
            p2=p2,
            I2=0.15,
            X2c_vals=jnp.stack((jnp.asarray(0.0), x2c1)),
            X2s_vals=jnp.stack((x2s0, jnp.asarray(0.02))),
            order="r3",
            nphi=41,
        )
        return (
            jnp.mean(sol.B20**2)
            + jnp.mean(sol.B2c**2)
            + jnp.mean(sol.flux_constraint_coefficient**2)
        )

    point = jnp.asarray((-1.5e5, 0.04, 0.03))
    step = jnp.asarray((50.0, 1e-5, 1e-5))
    value = jax.jit(objective)
    fd = [(value(point + h) - value(point - h)) / (2 * h.sum()) for h in jnp.diag(step)]
    for derivative in (jax.jacfwd, jax.jacrev):
        np.testing.assert_allclose(
            jax.jit(derivative(objective))(point) * step,
            jnp.asarray(fd) * step,
            rtol=1e-5,
            atol=1e-8,
        )
    batch = jnp.stack((point, point + step))
    np.testing.assert_allclose(
        jax.jit(jax.vmap(objective))(batch), [value(p) for p in batch], rtol=1e-12
    )
