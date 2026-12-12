"""Compatibility imports. New code uses composite_krr.search.kite."""

from composite_krr.search.kite.optimization import (
    competing_start as competing_start,
    early_expansions as early_expansions,
    finish_exact as finish_exact,
    optimize as optimize,
)
from composite_krr.search.kite.convergence import (
    GAIN_TOL as GAIN_TOL,
    PG_TOL as PG_TOL,
    SLOPE_TOL as SLOPE_TOL,
    alternate_start as alternate_start,
    converged as converged,
    diagonal_simplex as diagonal_simplex,
    low_gain as low_gain,
    normalized_objective as normalized_objective,
    project as project,
    residual as residual,
    simplex as simplex,
)
from composite_krr.search.kite.refinement import (
    Limit as Limit,
    Local as Local,
    TrialVectors as TrialVectors,
    deferred_gradient as deferred_gradient,
)
from composite_krr.search.kite.trials import (
    Search as Search,
    rebuild_distances as rebuild_distances,
)
