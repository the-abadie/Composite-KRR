"""Compatibility alias for composite_krr.reporting.artifacts."""
import sys

from composite_krr.reporting import artifacts as _implementation

sys.modules[__name__] = _implementation
