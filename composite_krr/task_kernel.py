"""Compatibility alias for composite_krr.kernels.task."""
import sys

from composite_krr.kernels import task as _implementation

sys.modules[__name__] = _implementation
