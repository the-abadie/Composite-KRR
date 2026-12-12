"""Compatibility alias for composite_krr.estimators.factory."""
import sys

from composite_krr.estimators import factory as _implementation

sys.modules[__name__] = _implementation
