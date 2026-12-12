"""Compatibility alias for composite_krr.runner."""
import sys

from composite_krr import runner as _implementation

sys.modules[__name__] = _implementation
