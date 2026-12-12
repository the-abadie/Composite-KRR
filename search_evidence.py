"""Compatibility alias for composite_krr.search.evidence."""
import sys

from composite_krr.search import evidence as _implementation

sys.modules[__name__] = _implementation
