"""Compatibility alias for composite_krr.cv.memory."""
import sys

from composite_krr.cv import memory as _implementation

sys.modules[__name__] = _implementation
