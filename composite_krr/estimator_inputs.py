"""Compatibility alias for composite_krr.estimators.inputs."""
import sys

from composite_krr.estimators import inputs as _implementation

sys.modules[__name__] = _implementation
