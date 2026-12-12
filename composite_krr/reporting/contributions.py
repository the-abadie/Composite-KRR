import logging
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.compose import TransformedTargetRegressor

import composite_krr.data.preprocessing as preprocess
from composite_krr.estimators.factory import make_composite_krr_regressor
from composite_krr.kernels.mixing import resolve_kernel_products
from composite_krr.search.orchestration import staged_random_search_cv

from .metrics import summarize_kernel_contribution_results

logger = logging.getLogger("kernel-contributions")


def evaluate_kernel_contributions(
    full_result,
    X,
    y,
    *,
    component_names: list[str],
    kernel_types: list[str],
    kernel_products=None,
    normalizations: list[str],
    pca_components=None,
    pca_whiten=False,
    target_normalization: str,
    smooth_inverse: bool = False,
    compute_dtype,
    scoring,
    cv,
    search_kwargs: dict,
    krr_backend: str = "exact",
    nystrom_kwargs: dict | None = None,
    output_dir: str | None = None,
    ddof: int = 1,
) -> tuple[list[dict], list[tuple[float, float, str]]]:
    component_names = list(component_names)
    kernel_types = list(kernel_types)
    normalizations = list(normalizations)
    pca_components = _resolve_sequence(
        "pca_components",
        pca_components,
        len(component_names),
        None,
    )
    pca_whiten = _resolve_sequence(
        "pca_whiten",
        pca_whiten,
        len(component_names),
        False,
    )
    n_components = len(component_names)
    nystrom_kwargs = {} if nystrom_kwargs is None else dict(nystrom_kwargs)
    timings = []

    if n_components == 0:
        raise ValueError("At least one kernel component is required.")
    if not (
        len(kernel_types)
        == len(normalizations)
        == len(pca_components)
        == len(pca_whiten)
        == n_components
    ):
        raise ValueError(
            "component_names, kernel_types, normalizations, pca_components, "
            "and pca_whiten must have matching lengths."
        )

    X = np.asarray(X, dtype=object)
    if X.ndim != 2 or X.shape[1] != n_components:
        raise ValueError(
            f"X must have shape (n_samples, {n_components}), got {X.shape}."
        )

    single_kernel_results = {}
    leave_one_out_results = {}
    all_component_indices = list(range(n_components))

    if n_components == 1:
        logger.warning(
            "Skipping kernel contribution evaluation: only one kernel "
            "component is present."
        )
        return [], [
            (0.0, 0.0, "Post-Processing: Single-Kernel Contribution Evaluation (Skipped)"),
            (0.0, 0.0, "Post-Processing: Leave-One-Out Kernel Ablations (Skipped)"),
        ]

    time_single_start = perf_counter()
    for component_index, kernel_name in enumerate(component_names):
        single_kernel_results[kernel_name] = _fit_component_subset(
            [component_index],
            label=f"single-kernel [{kernel_name}]",
            X=X,
            y=y,
            component_names=component_names,
            kernel_types=kernel_types,
            kernel_products=kernel_products,
            normalizations=normalizations,
            pca_components=pca_components,
            pca_whiten=pca_whiten,
            target_normalization=target_normalization,
            smooth_inverse=smooth_inverse,
            compute_dtype=compute_dtype,
            scoring=scoring,
            cv=cv,
            search_kwargs=search_kwargs,
            krr_backend=krr_backend,
            nystrom_kwargs=nystrom_kwargs,
            search_output_dir=None if output_dir is None else Path(output_dir) / "kernel_contribution_searches" / f"single_{component_index}",
        )
    time_single_end = perf_counter()
    timings.append(
        (
            time_single_start,
            time_single_end,
            "Post-Processing: Single-Kernel Contribution Evaluation",
        )
    )

    time_ablation_start = perf_counter()
    for component_index, kernel_name in enumerate(component_names):
        keep_indices = [
            index
            for index in all_component_indices
            if index != component_index
        ]
        leave_one_out_results[kernel_name] = _fit_component_subset(
            keep_indices,
            label=f"leave-one-out drop [{kernel_name}]",
            X=X,
            y=y,
            component_names=component_names,
            kernel_types=kernel_types,
            kernel_products=kernel_products,
            normalizations=normalizations,
            pca_components=pca_components,
            pca_whiten=pca_whiten,
            target_normalization=target_normalization,
            smooth_inverse=smooth_inverse,
            compute_dtype=compute_dtype,
            scoring=scoring,
            cv=cv,
            search_kwargs=search_kwargs,
            krr_backend=krr_backend,
            nystrom_kwargs=nystrom_kwargs,
            search_output_dir=None if output_dir is None else Path(output_dir) / "kernel_contribution_searches" / f"drop_{component_index}",
        )
    time_ablation_end = perf_counter()
    timings.append(
        (
            time_ablation_start,
            time_ablation_end,
            "Post-Processing: Leave-One-Out Kernel Ablations",
        )
    )

    rows = summarize_kernel_contribution_results(
        full_result,
        single_kernel_results=single_kernel_results,
        leave_one_out_results=leave_one_out_results,
        scoring=scoring,
        output_dir=output_dir,
        ddof=ddof,
    )
    return rows, timings


def _fit_component_subset(
    component_indices,
    *,
    label: str,
    X,
    y,
    component_names: list[str],
    kernel_types: list[str],
    kernel_products=None,
    normalizations: list[str],
    pca_components: list,
    pca_whiten: list[bool],
    target_normalization: str,
    smooth_inverse: bool = False,
    compute_dtype,
    scoring,
    cv,
    search_kwargs: dict,
    krr_backend: str,
    nystrom_kwargs: dict,
    search_output_dir=None,
):
    component_indices = list(component_indices)
    if not component_indices:
        raise ValueError("At least one component index is required.")

    products = resolve_kernel_products(kernel_products, len(component_names))
    remap = {old: new for new, old in enumerate(component_indices)}
    subset_products = [
        [remap[index] for index in factors]
        for factors in products if all(index in remap for index in factors)
    ]
    subset_names = [component_names[index] for index in component_indices]
    subset_kernel_types = [kernel_types[index] for index in component_indices]
    subset_norms = [normalizations[index] for index in component_indices]
    subset_pca_components = [pca_components[index] for index in component_indices]
    subset_pca_whiten = [pca_whiten[index] for index in component_indices]
    subset_estimator = TransformedTargetRegressor(
        regressor=make_composite_krr_regressor(
            krr_backend=krr_backend,
            names=subset_names,
            kernel_types=subset_kernel_types,
            kernel_products=subset_products,
            normalizations=subset_norms,
            pca_components=subset_pca_components,
            pca_whiten=subset_pca_whiten,
            normalize_kernel_weights=True,
            compute_dtype=compute_dtype,
            **nystrom_kwargs,
        ),
        transformer=preprocess.make_target_preprocessor(target_normalization, smooth_inverse=smooth_inverse),
    )

    logger.warning(
        f"Evaluating {label} kernel contribution model with "
        f"{len(component_indices)} component(s)."
    )
    return staged_random_search_cv(
        subset_estimator,
        X[:, component_indices],
        y,
        n_components=len(component_indices),
        scoring=scoring,
        cv=cv,
        **(dict(search_kwargs) | {"search_output_dir": search_output_dir,
                                  "search_context": {"label": label, "descriptor_ids": subset_names,
                                                     "kernel_types": subset_kernel_types,
                                                     "kernel_products": subset_products}}),
    )


def _resolve_sequence(name: str, values, n_items: int, default):
    if values is None:
        return [default] * n_items
    if isinstance(values, str) or np.isscalar(values):
        return [values] * n_items

    values = list(values)
    if len(values) != n_items:
        raise ValueError(
            f"{name} must have length {n_items}, got {len(values)}."
        )

    return values


def report_contributions(spec, search_result, X_train_val, y_train_val, cv, scoring, products, normalizations):
    """Repeat the configured fit with subsets of the training descriptors."""
    from composite_krr.estimators.factory import nystrom_options
    from composite_krr.search.options import search_options

    names = [d.id for d in spec.descriptors]
    kernel_types = [d.kernel for d in spec.descriptors]
    kernel_contribution_timings = []
    if spec.reporting.kernel_contributions:
        contribution_bayesian_trials = (
            spec.search.bayesian.trials
            if spec.reporting.contribution_bayesian_trials is None
            else spec.reporting.contribution_bayesian_trials
        )

        _, kernel_contribution_timings = evaluate_kernel_contributions(
            search_result,
            X_train_val,
            y_train_val,
            component_names=names,
            kernel_types=search_result.best_params_.get("regressor__kernel_types", kernel_types),
            kernel_products=products,
            normalizations=normalizations,
            pca_components=[d.pca_components for d in spec.descriptors],
            pca_whiten=[d.pca_whiten for d in spec.descriptors],
            target_normalization=spec.target.normalization,
            smooth_inverse=spec.target.smooth_inverse,
            compute_dtype=spec.execution.dtype,
            scoring=scoring,
            cv=cv,
            search_kwargs=search_options(spec, bayesian_trials=contribution_bayesian_trials),
            krr_backend=spec.model.backend,
            nystrom_kwargs=nystrom_options(spec),
            output_dir=spec.output.directory,
            ddof=1,
        )
    return kernel_contribution_timings
