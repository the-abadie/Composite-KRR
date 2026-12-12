"""Compatibility alias for composite_krr.kernels.mixing."""
import sys

from composite_krr.kernels import mixing as _implementation

sys.modules[__name__] = _implementation
