"""Compatibility alias for composite_krr.estimators.saved_model."""
import sys

from composite_krr.estimators import saved_model as _implementation

sys.modules[__name__] = _implementation
