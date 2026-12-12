"""Compatibility alias for composite_krr.data.splits."""
import sys

from composite_krr.data import splits as _implementation

sys.modules[__name__] = _implementation
