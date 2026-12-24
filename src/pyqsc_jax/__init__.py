"""Deprecated name of :mod:`nearax`: importing it gives the same modules and a warning."""

import sys
import warnings

import nearax  # noqa: F401

warnings.warn("pyqsc_jax is now nearax: import nearax instead.", FutureWarning, stacklevel=2)
for _name, _module in list(sys.modules.items()):
    if _name.split(".")[0] == "nearax":
        sys.modules[_name.replace("nearax", __name__, 1)] = _module
