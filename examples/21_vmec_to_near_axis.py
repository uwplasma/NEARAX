"""Near-axis fields of three published quasisymmetric equilibria, from their VMEC output."""

import os
from pathlib import Path
from urllib.request import urlretrieve

import matplotlib.pyplot as plt

import nearax as nax
from nearax.plotting import plot_vmec_fit

SIMSOPT = "https://raw.githubusercontent.com/hiddenSymmetries/simsopt/master/tests/test_files/"
QA_NFPX = "https://raw.githubusercontent.com/rogeriojorge/QA_nfpX/main/"
# Landreman and Paul, Phys. Rev. Lett. 128, 035001 (2022), and a three-period QA.
WOUTS = {
    "precise_QA": SIMSOPT + "wout_LandremanPaul2021_QA_lowres.nc",
    "precise_QH": SIMSOPT + "wout_LandremanPaul2021_QH_reactorScale_lowres_reference.nc",
    "QA_nfp3": QA_NFPX + "QA_nfp3/wout_final.nc",
}
S_MAX = 0.5  # fit the surfaces with less than half of the toroidal flux
OUTPUT = Path("examples/output")
SHOW_FIGURE = False

if os.environ.get("NEARAX_RUN_VMEX") != "1":
    print("Set NEARAX_RUN_VMEX=1 to run this example. It needs vmex and downloads three files.")
    raise SystemExit(0)

OUTPUT.mkdir(parents=True, exist_ok=True)
for name, url in WOUTS.items():
    wout = OUTPUT / f"wout_{name}.nc"
    if not wout.exists():
        urlretrieve(url, wout)
    fit = nax.from_vmec(wout, s_max=S_MAX)
    polished = nax.from_vmec(wout, s_max=S_MAX, polish=True)
    inputs = fit.solution.inputs
    print(f"\n{name}: helicity {int(fit.solution.helicity)}, r up to {float(fit.r[-1]):.3f} m")
    print(f"etabar {float(inputs.etabar):.4f} /m, B2c {float(inputs.B2c):.4f} T/m^2")
    print(f"I2 {float(inputs.I2):.3g} T/m, p2 {float(inputs.p2):.3g} Pa/m^2")
    for profile in ("B1c", "B1s"):
        print(f"rms {profile} / B1c: {float(fit.deviation(profile) / fit.mean('B1c')):.2e}")
    print(f"B20: VMEC {float(fit.mean('B20')):.4f}, near axis {float(fit.solution.B20_mean):.4f}")
    print(
        f"iota: VMEC {float(fit.iota):.4f}, near axis {float(fit.solution.iota):.4f},"
        f" with polish {float(polished.solution.iota):.4f}"
    )
    figure, _ = plot_vmec_fit(fit)
    figure.savefig(OUTPUT / f"21_vmec_to_near_axis_{name}.png", dpi=180)
    if SHOW_FIGURE:
        plt.show()
    plt.close(figure)
