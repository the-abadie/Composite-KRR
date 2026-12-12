"""Compatibility alias for composite_krr.backends.packed_distances."""
import sys

from composite_krr.backends import packed_distances as _implementation

sys.modules[__name__] = _implementation
