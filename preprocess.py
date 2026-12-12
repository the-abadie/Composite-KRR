"""Compatibility alias for composite_krr.data.preprocessing."""
import sys

from composite_krr.data import preprocessing as _implementation

sys.modules[__name__] = _implementation
