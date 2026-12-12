"""Compatibility alias for composite_krr.backends.torch_runtime."""
import sys

from composite_krr.backends import torch_runtime as _implementation

sys.modules[__name__] = _implementation
