"""Compatibility alias for composite_krr.backends.torch_distances."""
import sys

from composite_krr.backends import torch_distances as _implementation

sys.modules[__name__] = _implementation
