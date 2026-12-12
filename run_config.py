"""Compatibility alias for composite_krr.config.resolution."""
import sys

from composite_krr.config import resolution as _implementation

sys.modules[__name__] = _implementation
