"""Compatibility alias for composite_krr.data.descriptors."""
import sys

from composite_krr.data import descriptors as _implementation

sys.modules[__name__] = _implementation
