"""Compatibility alias for composite_krr.kernels.functions."""
import sys

from composite_krr.kernels import functions as _implementation

sys.modules[__name__] = _implementation
