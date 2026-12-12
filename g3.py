"""Compatibility alias for composite_krr.search.kite.screening."""
import sys

from composite_krr.search.kite import screening as _implementation

sys.modules[__name__] = _implementation
