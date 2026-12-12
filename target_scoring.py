"""Compatibility alias for composite_krr.cv.target_scoring."""
import sys

from composite_krr.cv import target_scoring as _implementation

sys.modules[__name__] = _implementation
