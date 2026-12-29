# Installation

NEARAX needs Python 3.10 or newer. Python 3.11 and newer need JAX 0.8.2 or newer, while Python 3.10
needs JAX 0.6.2, the last version for it. Older versions are excluded because JAX 0.4.38 gives wrong
jitted derivatives of the VMEC boundary. JAX 0.5.0 to 0.8.1 has a CPU bug
([jax-ml/jax#33479](https://github.com/jax-ml/jax/issues/33479)): inside `jax.jit`, picking entries
along a later axis of a constant array can give wrong values. The test suite passes on 0.6.2, but
your own code can be affected, so prefer Python 3.11 or newer.

```bash
python -m pip install nearax
```

To install the latest development version from source, run `python -m pip install git+https://github.com/uwplasma/NEARAX.git`.

This installs the solver, diagnostics, field-jet tools, VMEC export and Matplotlib
plotting helpers. Install `vmex` separately (`python -m pip install vmex`) when using
the differentiable VMEX equilibrium bridge.

The package was called pyQSC_JAX. Uninstall that first (`python -m pip uninstall pyqsc-jax`),
since both provide a `pyqsc_jax` folder. Until the release after the first NEARAX one,
`import pyqsc_jax` and the `pyqsc-jax` command still work and print a deprecation notice.
A requirement written `pyqsc-jax @ git+...` must become `nearax @ git+...`, because pip refuses
a changed name. A requirement pinned to a commit from before the rename keeps working.

From a clone, for development:

```bash
git clone https://github.com/uwplasma/NEARAX.git
cd NEARAX
python -m pip install -e '.[dev,docs]'
```

The package depends on `jax` and on [SOLVAX](https://github.com/uwplasma/SOLVAX) for the
implicit root and linear solves. It does not choose a JAX backend, so install the CPU, CUDA,
or other build from the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html).

## 64-bit arithmetic

All computations require 64-bit floats. The package never changes JAX configuration on
import, so enable them yourself, before any array is created:

```bash
export JAX_ENABLE_X64=1
```

or, at the top of a script,

```python
import jax
jax.config.update("jax_enable_x64", True)
```

In 32-bit mode the spectral derivatives, the second-order linear system and the field
Hessian lose most of their digits, and none of the numbers in this documentation apply.

## Units

SI throughout: lengths in metres, fields in tesla, `p2` in Pa/m², `I2` in T/m (the
pyQSC covariant-current normalization), `etabar` in 1/m, `B2c`, `B2s` and `B20` in T/m².
Angles and $\iota$ are dimensionless.
