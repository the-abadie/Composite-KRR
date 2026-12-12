"""Compatibility alias for composite_krr.reporting.streaming."""
import sys

from composite_krr.reporting import streaming as _implementation

sys.modules[__name__] = _implementation
