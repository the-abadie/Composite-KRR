"""Compatibility alias for composite_krr.data.readout."""
import sys

from composite_krr.data import readout as _implementation

sys.modules[__name__] = _implementation
