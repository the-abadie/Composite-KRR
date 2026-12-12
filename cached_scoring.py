"""Compatibility alias for composite_krr.cv.scoring."""
import sys

from composite_krr.cv import scoring as _implementation

sys.modules[__name__] = _implementation
