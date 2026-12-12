"""Compatibility alias for composite_krr.kernels.bandwidth."""
import sys

from composite_krr.kernels import bandwidth as _implementation

sys.modules[__name__] = _implementation
