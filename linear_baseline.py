"""Compatibility alias for composite_krr.estimators.baseline."""
import sys

from composite_krr.estimators import baseline as _implementation

sys.modules[__name__] = _implementation
