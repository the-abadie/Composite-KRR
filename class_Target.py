"""Compatibility alias for composite_krr.data.targets."""
import sys

from composite_krr.data import targets as _implementation

sys.modules[__name__] = _implementation
