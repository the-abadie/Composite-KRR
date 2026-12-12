"""Compatibility alias for composite_krr.reporting.contributions."""
import sys

from composite_krr.reporting import contributions as _implementation

sys.modules[__name__] = _implementation
