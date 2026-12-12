"""Compatibility alias for composite_krr.config.validation."""
import sys

from composite_krr.config import validation as _implementation

sys.modules[__name__] = _implementation
