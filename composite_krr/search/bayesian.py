import gc
import logging
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from sklearn.model_selection import cross_val_score

from composite_krr.cv.nystrom_folds import is_nystrom_distance_cache
from composite_krr.cv.nystrom_torch import nystrom_cache_to_pytorch
from composite_krr.cv.scoring import (
    normalize_cached_scoring_backend,
    score_estimator_params_from_cache,
)
from composite_krr.cv.targets import extract_regressor
from composite_krr.kernels.mixing import kernel_term_count
from composite_krr.reporting.history import bayesian_search_history
from composite_krr.search.bayesian_batches import _optimize_bayesian_search_batched
from composite_krr.search.bayesian_trials import (
    _as_component_bounds,
    _center_logits,
    _enqueue_initial_bayesian_trial,
    _params_from_bayesian_trial,
    _prefix_params,
    _suggest_bayesian_params,
    _unprefix_params,
    _validate_log_bounds,
)
from composite_krr.search.cache import _cache_distance_dtype
from composite_krr.search.evidence import MeaningfulProgress, json_safe
from composite_krr.search.parameters import _clone_with_params
from composite_krr.search.sampling import (
    _normalize_weights,
    _validate_kernel_weight_bounds,
)

logger = logging.getLogger("search")

try:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
except ImportError:
    optuna = None


@dataclass(frozen=True)
class BayesianSearchResult:
    study: object
    best_estimator_: object | None
    best_params_: dict
    best_score_: float
    best_split_scores_: np.ndarray
    search_history_: list[dict]
    estimator: object | None = None
    round_results_: tuple = ()
    stage_name: str = "Bayesian search"


def fit_bayesian_search(
    estimator,
    X,
    y,
    *,
    n_components: int,
    alpha_bounds: tuple[float, float],
    gamma_bounds: tuple[float, float] | list[tuple[float, float]],
    kernel_weight_bounds: tuple[float, float],
    initial_params: dict,
    scoring: str,
    cv,
    random_state=None,
    n_jobs=None,
    blas_threads: int | None = 1,
    timeout: float | None = None,
    patience: int | None = None,
    n_trials: int,
    prefix: str,
    stage_name: str = "Bayesian search",
    refit: bool = True,
    distance_cache=None,
    kernel_weight_center=None,
    kernel_weight_logit_radius: float = 1.5,
    sampler_options: dict | None = None,
    min_delta_absolute: float = 0.0,
    min_delta_relative: float = 0.0,
    journal=None,
    observations=None,
    cached_scoring_backend: str = "numpy",
    pytorch_device: str | None = "auto",
    pytorch_devices=None,
    pytorch_candidate_batch_size: int = 1,
    bayesian_batch_size: int = 1,
) -> BayesianSearchResult:
    if optuna is None:
        raise ImportError("Optuna is required for the optional Bayesian stage.")
    if n_trials <= 0:
        raise ValueError(f"n_trials must be positive, got {n_trials}.")
    if n_components <= 0:
        raise ValueError(f"n_components must be positive, got {n_components}.")
    if patience is not None and patience <= 0:
        raise ValueError(f"patience must be positive when set, got {patience}.")
    if type(bayesian_batch_size) is not int or bayesian_batch_size < 0:
        raise ValueError("bayesian_batch_size must be a non-negative int.")

    n_terms = kernel_term_count(extract_regressor(estimator), n_components)
    _validate_log_bounds("alpha_bounds", alpha_bounds)
    component_gamma_bounds = _as_component_bounds(gamma_bounds, n_components)
    _validate_kernel_weight_bounds(kernel_weight_bounds)
    if kernel_weight_logit_radius <= 0:
        raise ValueError(
            "kernel_weight_logit_radius must be positive, "
            f"got {kernel_weight_logit_radius}."
        )
    distance_cache = _prepare_bayesian_distance_cache(
        distance_cache,
        cached_scoring_backend=cached_scoring_backend,
        pytorch_device=pytorch_device,
        pytorch_devices=pytorch_devices,
    )
    sampler_seed = random_state if isinstance(random_state, int) else None
    from composite_krr.config.schema import TPESamplerConfig
    sampler_options = TPESamplerConfig.model_validate(sampler_options or {}).model_dump()
    progress = MeaningfulProgress(min_delta_absolute, min_delta_relative)
    sampler = optuna.samplers.TPESampler(seed=sampler_seed, **sampler_options)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    unprefixed_initial_params = _unprefix_params(initial_params, prefix)
    if kernel_weight_center is None and n_terms > 1:
        kernel_weight_center = unprefixed_initial_params["kernel_weights"]
    kernel_weight_center = (
        None
        if kernel_weight_center is None
        else _normalize_weights(kernel_weight_center, size=n_terms)
    )
    imported = _import_same_run_observations(
        study, observations or [], n_components=n_components, n_terms=n_terms,
        alpha_bounds=alpha_bounds, gamma_bounds=component_gamma_bounds,
        kernel_weight_center=kernel_weight_center,
        kernel_weight_logit_radius=kernel_weight_logit_radius,
    )
    imported_count = imported['accepted_count']
    if journal is not None and observations is not None:
        journal.append({'event':'observations_imported','stage':stage_name,**imported})
    _enqueue_initial_bayesian_trial(
        study,
        unprefixed_initial_params,
        n_components=n_components,
        n_terms=n_terms,
        kernel_weight_center=kernel_weight_center,
        kernel_weight_logit_radius=kernel_weight_logit_radius,
    )

    stage_recorder = None if journal is None else journal.stage(
        stage_name, requested_trials=n_trials, estimator=estimator, n_components=n_components,
        bounds={"alpha": alpha_bounds, "gammas": component_gamma_bounds,
                "weight_logit_center": _center_logits(kernel_weight_center, size=n_terms).tolist(),
                "weight_logit_radius": kernel_weight_logit_radius,
                "weight_logit_bounds": [[float(c - kernel_weight_logit_radius), float(c + kernel_weight_logit_radius)]
                                        for c in _center_logits(kernel_weight_center, size=n_terms)] if n_terms > 1 else [],
                "sampler": sampler_options, "sampler_seed": sampler_seed,
                "reuse_observations": observations is not None,
                "imported_observations": imported_count,
                "excluded_observations": imported['excluded_counts']})

    def record_completed_trial(study, trial):
        meaningful = progress.observe(trial.number, trial.value)
        if stage_recorder is not None:
            stage_recorder.trial(
                _params_from_bayesian_trial(trial.params, n_components=n_components, n_terms=n_terms),
                trial.user_attrs.get("split_scores", []), stage_trial=trial.number + 1 - imported_count,
                timing=trial.user_attrs.get("timing", {}),
                sampler_params=trial.params, meaningful_improvement=meaningful)

    def evaluate_trial(trial):
        started = perf_counter()
        params = _suggest_bayesian_params(
            trial,
            n_components=n_components,
            n_terms=n_terms,
            alpha_bounds=alpha_bounds,
            gamma_bounds=component_gamma_bounds,
            kernel_weight_bounds=kernel_weight_bounds,
            kernel_weight_center=kernel_weight_center,
            kernel_weight_logit_radius=kernel_weight_logit_radius,
        )
        if distance_cache is None:
            candidate = _clone_with_params(estimator, prefix=prefix, **params)
            scores = cross_val_score(
                candidate,
                X,
                y,
                scoring=scoring,
                cv=cv,
                n_jobs=n_jobs,
                error_score="raise",
            )
        else:
            scores = score_estimator_params_from_cache(
                estimator,
                _prefix_params(params, prefix),
                distance_cache,
                scoring=scoring,
                backend=cached_scoring_backend,
                n_jobs=n_jobs,
                blas_threads=blas_threads,
                pytorch_device=pytorch_device,
                pytorch_devices=pytorch_devices,
                pytorch_dtype=_cache_distance_dtype(distance_cache),
                pytorch_candidate_batch_size=pytorch_candidate_batch_size,
            )
        scores = np.asarray(scores, dtype=float)
        trial.set_user_attr("split_scores", scores.tolist())
        trial.set_user_attr("timing", {"scope": "trial", "evaluation_seconds": perf_counter() - started})
        if not np.all(np.isfinite(scores)):
            return -np.inf
        return float(np.mean(scores))

    def record_failed_trial(trial, error, timing):
        if stage_recorder is not None:
            try:
                params = _params_from_bayesian_trial(trial.params, n_components=n_components, n_terms=n_terms)
            except KeyError:
                params = dict(trial.params)
            stage_recorder.trial(params, [], stage_trial=trial.number + 1 - imported_count, timing=timing,
                                 sampler_params=trial.params, status="failed",
                                 error={"type": type(error).__name__, "message": str(error)})

    def objective(trial):
        started = perf_counter()
        try:
            return evaluate_trial(trial)
        except Exception as exc:
            record_failed_trial(trial, exc, {"scope": "trial", "evaluation_seconds": perf_counter() - started})
            raise

    milestones = _progress_milestones(n_trials)

    def log_progress(study, trial):
        completed = trial.number + 1 - imported_count
        if completed in milestones:
            logger.info(
                f"{stage_name} progress: "
                f"{completed}/{n_trials} ({completed / n_trials:.0%})"
            )

    def stop_after_patience(study, trial):
        if patience is None or trial.value is None:
            return

        trials_since_improvement = trial.number - progress.last_trial
        if trials_since_improvement >= patience:
            logger.warning(
                f"{stage_name} stopped after {trials_since_improvement} "
                "trials without improvement "
                f"(last meaningful improvement trial {progress.last_trial + 1 - imported_count})."
            )
            study.stop()

    if bayesian_batch_size <= 1:
        study.optimize(
            objective,
            n_trials=n_trials,
            timeout=timeout,
            callbacks=[record_completed_trial, log_progress, stop_after_patience],
        )
    else:
        _optimize_bayesian_search_batched(
            study,
            estimator,
            X,
            y,
            n_components=n_components,
            n_terms=n_terms,
            alpha_bounds=alpha_bounds,
            gamma_bounds=component_gamma_bounds,
            kernel_weight_bounds=kernel_weight_bounds,
            kernel_weight_center=kernel_weight_center,
            kernel_weight_logit_radius=kernel_weight_logit_radius,
            scoring=scoring,
            cv=cv,
            n_jobs=n_jobs,
            blas_threads=blas_threads,
            timeout=timeout,
            patience=patience,
            n_trials=n_trials,
            prefix=prefix,
            stage_name=stage_name,
            distance_cache=distance_cache,
            cached_scoring_backend=cached_scoring_backend,
            pytorch_device=pytorch_device,
            pytorch_devices=pytorch_devices,
            pytorch_candidate_batch_size=pytorch_candidate_batch_size,
            bayesian_batch_size=bayesian_batch_size,
            milestones=milestones,
            trial_callback=record_completed_trial,
            failure_callback=record_failed_trial,
            progress=progress,
            trial_offset=imported_count,
        )

    if stage_recorder is not None:
        trials = study.get_trials(deepcopy=False)
        reason = "trial_limit" if len(trials) - imported_count >= n_trials else (
            "patience" if patience is not None and trials[-1].number - progress.last_trial >= patience else "timeout")
        stage_recorder.finish(stop_reason=reason)

    best_params = study.best_trial.user_attrs.get('observed_params') or _params_from_bayesian_trial(
        study.best_trial.params,
        n_components=n_components,
        n_terms=n_terms,
        kernel_weight_center=kernel_weight_center,
    )
    best_split_scores = np.asarray(
        study.best_trial.user_attrs.get("split_scores", []),
        dtype=float,
    )
    distance_cache = None
    _release_cached_scoring_memory(cached_scoring_backend=cached_scoring_backend)
    best_estimator = None
    if refit:
        best_estimator = _clone_with_params(estimator, prefix=prefix, **best_params)
        best_estimator.fit(X, y)

    return BayesianSearchResult(
        stage_name=stage_name,
        study=study,
        best_estimator_=best_estimator,
        best_params_=_prefix_params(best_params, prefix),
        best_score_=float(study.best_value),
        best_split_scores_=best_split_scores,
        search_history_=bayesian_search_history(study, scoring=scoring),
        estimator=estimator,
    )


def _import_same_run_observations(
    study, observations, *, n_components, n_terms, alpha_bounds, gamma_bounds,
    kernel_weight_center, kernel_weight_logit_radius,
):
    """Only exact observed candidates inside this static sampler box are eligible."""
    distributions={'alpha':optuna.distributions.FloatDistribution(*alpha_bounds,log=True)}
    distributions.update({f'gamma_{i}':optuna.distributions.FloatDistribution(*bounds,log=True)
                          for i,bounds in enumerate(gamma_bounds)})
    if n_terms>1:
        center=_center_logits(kernel_weight_center,size=n_terms)
        distributions.update({f'kernel_weight_logit_{i}':optuna.distributions.FloatDistribution(
            float(value-kernel_weight_logit_radius),float(value+kernel_weight_logit_radius))
            for i,value in enumerate(center)})
    accepted=[];excluded={'invalid_scores':0,'invalid_params':0,'outside_bounds':0,'nonrepresentable_weights':0}
    for observation in observations:
        scores=np.asarray(observation['split_scores'],dtype=float)
        if not scores.size or not np.isfinite(scores).all():
            excluded['invalid_scores']+=1;continue
        params=observation['params'];gammas=np.asarray(params['gammas'],dtype=float)
        weights=np.asarray(params['kernel_weights'],dtype=float)
        if (gammas.shape!=(n_components,) or weights.shape!=(n_terms,) or
            not np.isfinite(gammas).all() or not np.isfinite(weights).all() or
            np.any(gammas<=0) or np.any(weights<0) or not np.isclose(weights.sum(),1.,rtol=1e-12,atol=1e-12) or
            not np.isfinite(params['alpha']) or params['alpha']<=0):
            excluded['invalid_params']+=1;continue
        if np.any(weights==0):
            excluded['nonrepresentable_weights']+=1;continue
        sampler_params={'alpha':float(params['alpha']),**{f'gamma_{i}':float(g) for i,g in enumerate(gammas)}}
        if n_terms>1:
            logits=np.log(weights);logits-=logits.mean()
            # Softmax is unchanged by a common offset. Retain any representable
            # weight vector, even if its zero-mean logits alone miss the box.
            low=max(distributions[f'kernel_weight_logit_{i}'].low-value for i,value in enumerate(logits))
            high=min(distributions[f'kernel_weight_logit_{i}'].high-value for i,value in enumerate(logits))
            if low>high:
                excluded['outside_bounds']+=1;continue
            logits+=min(max(0.,low),high)
            sampler_params.update({f'kernel_weight_logit_{i}':float(g) for i,g in enumerate(logits)})
        if any(not distribution.low<=sampler_params[key]<=distribution.high
               for key,distribution in distributions.items()):
            excluded['outside_bounds']+=1;continue
        record=json_safe(dict(params=params,split_scores=scores,mean_score=float(scores.mean()),
            sampler_params=sampler_params,source_stage=observation['source_stage'],source_trial=observation['source_trial']))
        study.add_trial(optuna.trial.create_trial(params=sampler_params,distributions=distributions,
            value=record['mean_score'],user_attrs={'reused_observation':True,'observed_params':record['params'],
            'split_scores':record['split_scores'],'source_stage':record['source_stage'],'source_trial':record['source_trial']}))
        accepted.append(record)
    return dict(accepted_count=len(accepted),excluded_counts=excluded,observations=accepted)


def _prepare_bayesian_distance_cache(
    distance_cache,
    *,
    cached_scoring_backend: str,
    pytorch_device: str | None,
    pytorch_devices,
):
    if distance_cache is None:
        return None
    if is_nystrom_distance_cache(distance_cache):
        if normalize_cached_scoring_backend(cached_scoring_backend) == "numpy":
            return distance_cache
        if distance_cache.backend == "pytorch":
            return distance_cache
        logger.info(
            "Transferring Bayesian Nyström distance cache to PyTorch device %s.",
            pytorch_device,
        )
        return nystrom_cache_to_pytorch(
            distance_cache,
            device=pytorch_device,
            devices=pytorch_devices,
            dtype=_cache_distance_dtype(distance_cache),
        )

    if normalize_cached_scoring_backend(cached_scoring_backend) == "numpy":
        return distance_cache

    from composite_krr.backends.torch_cache import (
        TorchDistanceCache,
        distance_cache_to_pytorch,
    )

    if isinstance(distance_cache, TorchDistanceCache):
        return distance_cache

    logger.info(
        "Transferring Bayesian distance cache to PyTorch device %s.",
        pytorch_device,
    )
    return distance_cache_to_pytorch(
        distance_cache,
        device=pytorch_device,
        devices=pytorch_devices,
        dtype=_cache_distance_dtype(distance_cache),
    )


def _release_cached_scoring_memory(*, cached_scoring_backend: str) -> None:
    gc.collect()
    if normalize_cached_scoring_backend(cached_scoring_backend) != "pytorch":
        return

    try:
        from composite_krr.backends.torch_runtime import require_torch

        torch = require_torch()
    except ImportError:
        return

    if torch.cuda.is_available():
        for device_index in range(torch.cuda.device_count()):
            with torch.cuda.device(device_index):
                torch.cuda.empty_cache()


def _progress_milestones(n_trials: int) -> set[int]:
    return {
        int(np.ceil(n_trials * fraction / 10))
        for fraction in range(1, 11)
    }
