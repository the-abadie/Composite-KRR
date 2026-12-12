"""Compatibility alias for composite_krr.config.schema."""
import sys

from composite_krr.config import schema as _implementation

sys.modules[__name__] = _implementation
