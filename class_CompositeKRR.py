"""Compatibility alias for composite_krr.backends.numpy_solver."""
import sys

from composite_krr.backends import numpy_solver as _implementation

sys.modules[__name__] = _implementation
