"""Compatibility alias for composite_krr.config.legacy."""
import sys

from composite_krr.config import legacy as _implementation

sys.modules[__name__] = _implementation
