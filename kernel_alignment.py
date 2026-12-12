"""Compatibility alias for composite_krr.reporting.alignment."""
import sys

from composite_krr.reporting import alignment as _implementation

sys.modules[__name__] = _implementation
