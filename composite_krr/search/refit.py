"""Select the best CV stage, refit and return a common search result."""
import logging
from dataclasses import dataclass

import numpy as np
from sklearn.base import clone

from composite_krr.reporting.history import (
    combined_random_search_history,
    offset_bayesian_search_history,
)
from composite_krr.reporting.logging_utils import time_dif
from composite_krr.search.bayesian import BayesianSearchResult

time_log = logging.getLogger("timing")

logger = logging.getLogger("search")

from composite_krr.search.cache import _release_cached_scoring_memory


@dataclass(frozen=True)
class StagedRandomSearchResult:
    stage1: object
    stage2: object
    stage3: object | None
    final_params: dict
    timings: list[tuple[float, float, str]]
    bayesian_stage: BayesianSearchResult | None = None
    final_estimator_: object | None = None
    search_evidence_: dict | None = None
    coupling_stage: object | None = None
    family_stages: tuple = ()
    extra_local_stages: tuple = ()
    ordered_stages: tuple = ()

    @property
    def stages(self) -> tuple[object, ...]:
        return tuple(
            stage
            for stage in (self.stage1, self.stage2, *self.extra_local_stages, self.stage3, *self.family_stages)
            if stage is not None
        )

    @property
    def final_stage(self):
        if self.ordered_stages:
            return _best_search_stage([*self.ordered_stages, *([self.coupling_stage] if self.coupling_stage else [])])
        return _best_search_stage(
            [
                stage
                for stage in (*self.stages, self.bayesian_stage, self.coupling_stage)
                if stage is not None
            ]
        )

    @property
    def best_estimator_(self):
        if self.final_estimator_ is None:
            raise AttributeError(
                "This search result was created with refit=False and does not "
                "have a fitted best_estimator_."
            )
        return self.final_estimator_

    @property
    def best_params_(self) -> dict:
        return self.final_params

    @property
    def best_score_(self) -> float:
        return float(self.final_stage.best_score_)

    @property
    def random_search_history_(self) -> list[dict]:
        return combined_random_search_history(self.stages)

    @property
    def random_search_improvements_(self) -> list[dict]:
        return [
            record
            for record in self.random_search_history_
            if record["improved"]
        ]

    @property
    def bayesian_search_history_(self) -> list[dict]:
        if self.bayesian_stage is None:
            return []

        random_history = self.random_search_history_
        initial_best_score = -np.inf
        initial_best_validation_error = np.inf
        if random_history:
            initial_best_score = random_history[-1]["best_mean_test_score"]
            initial_best_validation_error = random_history[-1][
                "best_validation_error"
            ]

        return offset_bayesian_search_history(
            self.bayesian_stage.search_history_,
            iteration_offset=len(random_history),
            initial_best_score=initial_best_score,
            initial_best_validation_error=initial_best_validation_error,
        )


def _finish_search(selected_stage, original_estimator, X, y, final_params, refit,
                   cached_scoring_backend, stage_clock, timings, journal, **stages):
    final_estimator = None
    if refit:
        timings.extend(_release_cached_scoring_memory(
            cached_scoring_backend=cached_scoring_backend, stage_clock=stage_clock,
        ))
        time_log.info("Beginning final model refit.")
        start = stage_clock()
        final_estimator = _fit_final_estimator_from_stage(
            selected_stage,
            original_estimator,
            X,
            y,
            final_params=final_params,
        )
        end = stage_clock()
        timings.append((start, end, "Training: Final Refit"))
        time_log.info("Final model refit completed in %s.", time_dif(start, end))
    logger.debug(
        "Selected %s as final model with CV score %.6g.",
        getattr(selected_stage, "stage_name", "Bayesian search"),
        selected_stage.best_score_,
    )

    evidence = None
    if journal is not None:
        start = stage_clock()
        evidence = journal.finish(selected={
            "stage": getattr(selected_stage, "stage_name", "Bayesian search"),
            "score": float(selected_stage.best_score_),
            "params": final_params,
        })
        timings.append((start, stage_clock(), "Training: Search Journal Finalization"))
    return StagedRandomSearchResult(
        search_evidence_=evidence,
        final_params=final_params, timings=timings, final_estimator_=final_estimator, **stages,
    )


def _best_search_stage(stages):
    if not stages:
        raise ValueError("At least one search stage is required.")

    finite_stages = [
        stage
        for stage in stages
        if np.isfinite(float(getattr(stage, "best_score_", -np.inf)))
    ]
    if not finite_stages:
        raise ValueError("No search stage has a finite best CV score.")

    return max(finite_stages, key=lambda stage: float(stage.best_score_))


def _fit_final_estimator_from_stage(
    selected_stage,
    estimator,
    X,
    y,
    *,
    final_params: dict,
):
    best_estimator = getattr(selected_stage, "best_estimator_", None)
    if best_estimator is not None:
        return best_estimator

    final_estimator = clone(estimator)
    final_estimator.set_params(**final_params)
    final_estimator.fit(X, y)
    return final_estimator
