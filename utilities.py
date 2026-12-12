"""Compatibility alias for composite_krr.reporting.logging_utils."""
import sys

from composite_krr.reporting import logging_utils as _implementation

sys.modules[__name__] = _implementation
