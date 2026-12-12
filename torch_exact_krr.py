"""Compatibility alias for composite_krr.backends.torch_solver."""
import sys

from composite_krr.backends import torch_solver as _implementation

sys.modules[__name__] = _implementation
