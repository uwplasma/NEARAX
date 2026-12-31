"""Near-axis fits of equilibria: exact synthetic spectra and stored precise QA and QH."""

import sys
import warnings
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pytest

import nearax as nax
from nearax.plotting import plot_vmec_fit
from nearax.vmec_fit import _fit, _polish, _warn_if_poor

DATA = Path(__file__).resolve().parents[1] / "data" / "vmec_fit.npz"
OPTIONS = dict(skip=5, degree=3, nphi=61, order=2)


def _synthetic(solution, surfaces=12, origin=np.pi):
    """Boozer harmonics that VMEC would give for the fields and first-order shape of a solution."""

    q, nfp, nphi = solution, solution.inputs.axis.nfp, solution.inputs.nphi
    psi_edge = 1e-3
    s = (np.arange(surfaces) + 0.5) / surfaces
    r = np.sqrt(2 * psi_edge * s / float(q.B0))[:, None]
    turns = int(q.helicity)
    n = np.arange(-(nphi // 2), nphi // 2 + 1)
    xm, xn = np.repeat((0, 1, 2), n.size), np.tile(n, 3) * nfp

    def modes(values, m):
        """Real and imaginary parts of the (theta_B, phi) harmonics of a profile."""
        phase = np.exp(1j * np.outer(np.asarray(q.varphi), (m * turns - n) * nfp))
        values = np.broadcast_to(np.asarray(values), nphi) + 0j
        # theta = 0 is outboard in VMEC, half a turn from vartheta = 0 for etabar > 0.
        return np.exp(1j * m * origin) * np.linalg.solve(phase, values)

    table = {name: np.zeros((surfaces, xm.size), complex) for name in "brzpg"}
    table["b"][:, xm == 0] = modes(q.B0, 0) + r**2 * modes(q.B20, 0)
    table["b"][:, xm == 1] = r * modes(q.B0 * q.etabar, 1)
    table["b"][:, xm == 2] = r**2 * modes(q.B2c + 1j * q.B2s, 2)
    X1, Y1 = q.X1c + 1j * q.X1s, q.Y1c + 1j * q.Y1s
    g = q.geometry
    shift = X1[:, None] * g.normal_cylindrical + Y1[:, None] * g.binormal_cylindrical
    for name, values in zip("rpz", (shift[:, 0], shift[:, 1] / q.R0, shift[:, 2]), strict=True):
        table[name][:, xm == 1] = r * modes(values, 1)
    volume = abs(float(q.G0)) / float(q.B0) ** 2 + r**2 * float(q.d2_volume_d_psi2 * q.B0 / 2) / (
        4 * np.pi**2
    )
    table["g"][:, (xm == 0) & (xn == 0)] = -volume
    cosine = {f"{name}mnc_b": jnp.asarray(value.real) for name, value in table.items()}
    sine = {f"{name}mns_b": jnp.asarray(-value.imag) for name, value in table.items()}
    return (
        cosine
        | sine
        | dict(
            xm_b=xm,
            xn_b=xn,
            s_b=s,
            psi_edge=psi_edge,
            iota_b=np.full(surfaces, -float(q.iota)),
            I_b=-float(q.I2) * r[:, 0] ** 2,
            pressure_b=5.0 + float(q.p2) * r[:, 0] ** 2,
            axis=q.inputs.axis,
            symmetric=False,
        )
    )


def _stored(name):
    with np.load(DATA) as data:
        stored = {key.split("/")[1]: data[key] for key in data.files if key.startswith(name)}
    nfp = int(stored.pop("nfp"))
    axis = nax.Axis(rc=stored.pop("rc"), zs=stored.pop("zs"), nfp=nfp)
    empty = {f"{name}mn{kind}_b": None for name, kind in ("bs", "rs", "zc", "pc")}
    return stored | empty | dict(axis=axis, symmetric=True)


@pytest.mark.parametrize(
    "name, reverse",
    [("r1 section 5.3", False), ("r2 section 5.5", False), ("r2 section 5.5", True)],
)
def test_exact_harmonics_return_the_solution(name, reverse):
    """Handedness, helicity, half turns, asymmetry, current and pressure all come back."""

    exact = nax.Qsc.from_paper(name, nphi=61, order=2)
    if float(exact.etabar) < 0:
        exact = nax.solve(**{**vars(exact.inputs), "etabar": -exact.etabar})
    spectrum = _synthetic(exact, origin=0.7 if reverse else np.pi)
    if reverse:  # B -> -B changes the sign of the flux and of the current
        spectrum |= dict(psi_edge=-spectrum["psi_edge"], I_b=-spectrum["I_b"])
    fit = _fit(spectrum, **OPTIONS)
    for field in ("etabar", "B0", "sigma0", "I2", "p2", "B2c", "B2s"):
        expected = getattr(exact.inputs, field)
        np.testing.assert_allclose(
            getattr(fit.solution.inputs, field), expected, rtol=1e-7, atol=1e-7, err_msg=field
        )
    for field in ("iota", "sigma", "elongation", "B20", "d2_volume_d_psi2"):
        expected = getattr(exact, field)
        np.testing.assert_allclose(getattr(fit, field), expected, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(getattr(fit.solution, field), expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(*fit.surface_field_strength(), rtol=1e-6)


@pytest.mark.parametrize("name", ["QA", "QH"])
def test_precise_equilibria_match_their_published_near_axis_fields(name):
    """etabar and iota of the stored equilibria against the published near-axis fits."""

    fit = _fit(_stored(name), **OPTIONS)
    published = nax.Qsc.from_paper(f"precise {name}", nphi=61, order=2)
    q = fit.solution
    # They are mirror images of the equilibria: Z, iota and helicity change sign.
    assert float(q.zs[1] * published.zs[1]) < 0
    length = float(q.rc[0] / published.rc[0])
    assert int(q.helicity) == -int(published.helicity)
    np.testing.assert_allclose(q.etabar * length, abs(published.etabar), rtol=5e-3)
    # With 50 surfaces the iota of the QH equilibrium is 0.5 % low near the axis. The error falls
    # to 0.3 % with 201 surfaces.
    np.testing.assert_allclose(fit.iota, -published.iota, rtol=1e-2)
    np.testing.assert_allclose(q.iota, -published.iota, rtol=5e-3)
    assert float(fit.deviation("B1c") / fit.mean("B1c")) < 1e-2
    assert float(fit.deviation("B1s") / fit.mean("B1c")) < 1e-2
    equilibrium, near_axis = fit.surface_field_strength()
    assert float(jnp.max(jnp.abs(equilibrium / near_axis - 1))) < 5e-3

    if name == "QH":
        polished = _polish(fit)
        assert abs(polished.solution.iota - fit.iota) < 0.5 * abs(q.iota - fit.iota)


def test_starting_at_the_other_symmetry_plane_changes_nothing():
    """A shift by half a period changes the sign of odd toroidal harmonics only."""

    spectrum = _stored("QH")
    axis = spectrum["axis"]
    flip = (-1.0) ** np.arange(axis.nfourier)
    signs = (-1.0) ** (spectrum["xn_b"] / axis.nfp)
    shifted = {k: v * signs for k, v in spectrum.items() if v is not None and k[1:3] == "mn"}
    shifted["axis"] = nax.Axis(rc=axis.rc * flip, zs=axis.zs * flip, nfp=axis.nfp)
    fits = [_fit(case, **OPTIONS) for case in (spectrum, spectrum | shifted)]
    for field in ("etabar", "iota", "B2c", "B20_mean"):
        a, b = (getattr(fit.solution, field) for fit in fits)
        np.testing.assert_allclose(a, b, rtol=1e-6)


def test_poor_fit_gives_a_warning():
    """One warning with the numbers for a poor fit, none for a good fit."""

    fit = _fit(_stored("QA"), **OPTIONS)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _warn_if_poor(fit, polished=False)
        _warn_if_poor(replace(fit, solution=replace(fit.solution, iota=0.0), iota=1e-24), False)
    with pytest.warns(UserWarning, match="Poor near-axis fit: iota .* polish=True"):
        _warn_if_poor(replace(fit, iota=1.1 * fit.iota), polished=False)
    with pytest.warns(UserWarning, match="nan"):
        _warn_if_poor(replace(fit, B1s=fit.B1s * np.nan), polished=False)
    varying = replace(fit, B1c=fit.B1c * (1 + 0.1 * jnp.cos(2 * fit.solution.varphi)))
    with pytest.warns(UserWarning, match="B1c and B1s from quasisymmetry are 7.0% and 0.0%"):
        _warn_if_poor(varying, polished=True)


def test_plot_and_errors():
    """The figure has six panels, and unsuitable input is refused."""

    spectrum = _stored("QA")
    figure, axes = plot_vmec_fit(_fit(spectrum, **OPTIONS))
    assert axes.shape == (2, 3) and "VMEC" in axes[1, 0].get_title()
    plt.close(figure)
    figure, _ = plot_vmec_fit(_fit(spectrum, **{**OPTIONS, "order": 1}))
    plt.close(figure)
    with pytest.raises(ValueError, match="surfaces"):
        _fit(spectrum, **{**OPTIONS, "skip": 23})
    helical = spectrum | dict(xn_b=spectrum["xn_b"] + 2 * (spectrum["xm_b"] == 1))
    with pytest.raises(ValueError, match="quasisymmetry"):
        _fit(helical, **OPTIONS)


def test_files_and_states_give_the_same_fit(monkeypatch):
    """Both readers pass the axis, profiles and surfaces on. Live VMEX runs in integration."""

    stored = _stored("QA")
    axis, s, zero = stored["axis"], stored["s_b"], np.zeros(9)
    full = {name: np.append(stored[name], np.nan) for name in ("s_b", "pressure_b")}
    full["s_b"][-1] = 0.51  # a surface beyond s_max, which the readers leave out
    table = {k: v for k, v in stored.items() if k[1:3] == "mn"}
    wout = SimpleNamespace(
        raxis_cc=axis.rc,
        raxis_cs=zero,
        zaxis_cc=zero,
        zaxis_cs=-axis.zs,
        lasym=False,
        nfp=axis.nfp,
        phi=[0.0, 2 * np.pi * stored["psi_edge"]],
        pres=np.append(0.0, full["pressure_b"]),
    )

    class Transform:
        def read_wout_data(self, data, flux):
            assert data is wout and flux
            self.s_in = full["s_b"]

        def run_jax(self):
            assert self.compute_surfs == list(range(s.size))
            names = dict(ixm_b="xm_b", ixn_b="xn_b", buco_b="I_b", iota_b="iota_b")
            return table | {new: stored[old] for new, old in names.items()}

    def spectrum(state, runtime, *, surfaces, mboz, nboz, geometry):
        np.testing.assert_allclose(surfaces, s)
        assert geometry
        names = ("xm_b", "xn_b", "I_b", "iota_b", "s_b", "psi_edge")
        return table | {name: stored[name] for name in names} | dict(nfp=axis.nfp)

    tables = dict(xm=np.zeros(9), rmnc=axis.rc[None], zmns=-axis.zs[None])
    vmex = ModuleType("vmex")
    vmex.read_wout = lambda path: wout
    vmex.wout_tables_from_state = lambda state, runtime: tables
    omnigenity = ModuleType("vmex.core.omnigenity")
    omnigenity.boozer_spectrum_state = spectrum
    booz = ModuleType("booz_xform_jax")
    booz.Booz_xform = Transform
    modules = dict(vmex=vmex, booz_xform_jax=booz)
    modules |= {"vmex.core": ModuleType("vmex.core"), "vmex.core.omnigenity": omnigenity}
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    cells = round(0.5 / s[0])
    setup = SimpleNamespace(lasym=False, mass=np.zeros(cells + 1))
    runtime = SimpleNamespace(setup=setup, gamma=0.0)
    state = SimpleNamespace(R_cos=np.zeros((cells + 1, 1)))
    solved = SimpleNamespace(solution=SimpleNamespace(state=state, runtime=runtime))
    expected = _fit(stored, **OPTIONS)
    for equilibrium in ("wout.nc", wout, solved):
        fit = nax.from_vmec(equilibrium)
        for name in ("iota", "etabar", "B2c", "p2", "R0", "Z0"):
            actual, reference = getattr(fit.solution, name), getattr(expected.solution, name)
            np.testing.assert_allclose(actual, reference, rtol=1e-10, atol=1e-12)
    runtime.gamma = 5 / 3
    with pytest.raises(ValueError, match="gamma"):
        nax.from_vmec(solved)
