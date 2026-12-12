"""Compatibility alias for composite_krr.kernels.metrics."""
import sys

from composite_krr.kernels import metrics as _implementation

sys.modules[__name__] = _implementation
