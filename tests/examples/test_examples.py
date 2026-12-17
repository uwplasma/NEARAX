"""Every checked-in example must execute as a direct, headless script."""

from __future__ import annotations

import csv
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_SCRIPTS = tuple(sorted((REPOSITORY_ROOT / "examples").glob("[0-9][0-9]_*.py")))


@pytest.mark.slow
@pytest.mark.parametrize("script", EXAMPLE_SCRIPTS, ids=lambda path: path.stem)
def test_example_executes_as_direct_script(script: Path, tmp_path: Path) -> None:
    """The example runs to completion as a direct headless script from a scratch directory."""

    environment = os.environ.copy()
    environment.update(
        {"JAX_ENABLE_X64": "true", "MPLBACKEND": "Agg", "PYTHONPATH": str(REPOSITORY_ROOT / "src")}
    )
    subprocess.run(
        (sys.executable, str(script)), cwd=tmp_path, env=environment, check=True, timeout=180
    )
    if script.stem == "07_build_database":
        check_database(tmp_path / "examples/output/07_build_database.csv")


def check_database(path):
    """Compare each exported row with a serial solve, including the unpadded tail."""
    import jax
    import numpy as np

    from pyqsc_jax import Qsc

    def loss(eta, b2c):
        return (
            Qsc(
                rc=[1.0, 0.09],
                zs=[0.0, -0.09],
                nfp=2,
                nphi=31,
                order=2,
                etabar=eta,
                B2c=b2c,
                I2=0.9,
                p2=-600000.0,
            ).B20_residual
            ** 2
        )

    reference = jax.jit(jax.value_and_grad(loss))
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 15
    assert [r["id"] for r in rows if r["selected"] == "True"] == ["0", "1"]
    for i, row in enumerate(rows):
        assert int(row["id"]) == i and row["valid"] == "True"
        eta, b = float(row["etabar"]), float(row["B2c"])
        np.testing.assert_allclose([eta, b], [0.75 + 0.1 * (i // 3), -0.9 + 0.2 * (i % 3)])
        value, slope = reference(eta, b)
        np.testing.assert_allclose(
            [float(row["loss"]), float(row["d_loss_d_etabar"])],
            [value, slope],
            rtol=1e-8,
            atol=1e-11,
        )
        if i in (1, 14):
            h = 1e-5
            fd = (reference(eta + h, b)[0] - reference(eta - h, b)[0]) / (2 * h)
            np.testing.assert_allclose(slope, fd, rtol=1e-6, atol=1e-9)
