"""Compatibility imports. New code uses composite_krr.search.kite."""

from composite_krr.search.kite.multistart import (
    _Deadline as _Deadline,
    _starts as _starts,
    optimize as optimize,
)
from composite_krr.search.kite.budget import (
    SearchClock as SearchClock,
)
from composite_krr.search.kite.gradients import (
    _contract as _contract,
    _contract_block as _contract_block,
    _log_derivative as _log_derivative,
)
from composite_krr.search.kite.objective import (
    FoldCholeskyError as FoldCholeskyError,
    _fold_scale as _fold_scale,
    _inverse_and_slope as _inverse_and_slope,
    _promoted_kernel as _promoted_kernel,
    evaluate as evaluate,
)
from composite_krr.cv.memory import (
    slabs as slabs,
)
