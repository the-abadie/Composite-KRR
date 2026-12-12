"""Compatibility alias for composite_krr.data.target_arrays."""
import sys

from composite_krr.data import target_arrays as _implementation

sys.modules[__name__] = _implementation
