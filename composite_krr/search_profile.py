"""Compatibility alias for composite_krr.search.profile."""
import sys

from composite_krr.search import profile as _implementation

sys.modules[__name__] = _implementation
