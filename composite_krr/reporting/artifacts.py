"""Machine-readable evidence emitted directly by a completed engine run."""
import hashlib
import importlib.metadata
import json
import os
import platform
import resource
from pathlib import Path

import numpy as np


def file_record(path):
    """Checksum a report or other artifact without interpreting its contents."""
    path = Path(path)
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return {"path": str(path), "sha256": digest}


def array_record(path, *, archive_key=None):
    path = Path(path)
    digest = file_record(path)["sha256"]
    if path.suffix.lower() == ".json":
        from composite_krr.data.storage import ShardedDescriptorArray
        data = ShardedDescriptorArray(path, archive_key)
        return {"path": str(path), "sha256": digest, "shape": list(data.shape),
                "dtype": str(data.dtype), "archive_key": data.archive_key,
                "storage": "compressed_npz_shards", "manifest": data.manifest}
    data = np.load(path, mmap_mode="r")
    if isinstance(data, np.lib.npyio.NpzFile):
        data.close()
        return {"path": str(path), "sha256": digest}
    return {"path": str(path), "sha256": digest,
            "shape": list(data.shape), "dtype": str(data.dtype)}


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unsupported JSON value: {type(value)}")


def fitted_target_record(transformer):
    """Record the final transform, including nested sign/power/scaling steps."""
    name = transformer.__class__.__name__
    result = {"type": name}
    if name == "Pipeline":
        result["steps"] = [dict(name=label, **fitted_target_record(step))
                           for label, step in transformer.steps]
    elif name in {"PowerTransformer", "BoundedYeoJohnsonTransformer"}:
        result.update(method=transformer.method, lambdas=transformer.lambdas_.tolist(),
            standardize=transformer.standardize, mean=transformer._scaler.mean_.tolist(),
            scale=transformer._scaler.scale_.tolist())
        if name == "BoundedYeoJohnsonTransformer":
            result["lambda_bounds"] = list(transformer.lambda_bounds)
            if transformer.smooth_inverse:
                result["smooth_inverse"] = dict(method="tanh", width_sd=1.,
                    z_min=transformer.z_min_.tolist(), z_max=transformer.z_max_.tolist())
    elif name == "StandardScaler":
        result.update(mean=transformer.mean_.tolist(), scale=transformer.scale_.tolist())
    elif name in {"AsinhIQRTransformer", "SignedLogIQRTransformer"}:
        result.update(q25=transformer.q25_.tolist(), q75=transformer.q75_.tolist(),
            iqr=transformer.iqr_.tolist(), scale=transformer.scale_.tolist(),
            scale_source=transformer.scale_source_.tolist(), quantile_method="linear",
            function=("asinh((y - offset) / scale)" if name == "AsinhIQRTransformer" else
                      "sign(y - offset) * log1p(abs(y - offset) / scale)"),
            inverse_function=("offset + scale * sinh(z)" if name == "AsinhIQRTransformer" else
                              "offset + scale * sign(z) * expm1(abs(z))"),
            center=transformer.center, offset=transformer.center_.tolist(),
            centering_estimation="training median" if transformer.center else "none")
    elif name == "FunctionTransformer":
        result.update(function=getattr(transformer.func, "__name__", None),
            inverse_function=getattr(transformer.inverse_func, "__name__", None))
    return result


def save_run_metrics(spec, search_result, cv, idx_train, idx_test, y_train,
                     test_summary, *, elapsed_seconds, training_seconds, target_names=None,
                     warmup=None, stage_timings=None, kernel_alignment=None, phase_profile=None,
                     identity=None):
    from composite_krr.config.resolution import write_immutable
    from composite_krr.reporting.metrics import best_validation_fold_errors

    output = Path(spec.output.directory)
    folds = {}
    for index, (train, val) in enumerate(cv.split(np.empty(len(idx_train)))):
        folds[f"train_{index}"] = idx_train[train]
        folds[f"validation_{index}"] = idx_train[val]
    np.savez(output / "validation_folds.npz", **folds)
    scoring = "neg_root_mean_squared_error" if spec.search.scoring == "rmse" else spec.search.scoring
    errors = best_validation_fold_errors(search_result, scoring=scoring)
    runtime = {"hostname": platform.node(), "python": platform.python_version(),
               "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               "slurm": {k: v for k, v in os.environ.items() if k.startswith("SLURM_")},
               "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "versions": {}}
    if identity is not None:
        runtime["kite"] = identity
    for package in ("numpy", "scipy", "scikit-learn", "optuna", "torch", "pydantic"):
        try:
            runtime["versions"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    if spec.execution.backend == "pytorch":
        import torch
        runtime["cuda_runtime"] = torch.version.cuda
        runtime["gpus"] = [{"index": i, "name": torch.cuda.get_device_name(i),
                            "peak_allocated_bytes": torch.cuda.max_memory_allocated(i)}
                           for i in range(torch.cuda.device_count())]
        from composite_krr.cv.memory import finish
        finish(runtime)
    blocks = [array_record(d.path, archive_key=d.archive_key) for d in spec.descriptors]
    if target_names is None:
        from composite_krr.data.targets import target_names as infer_target_names
        target_names = infer_target_names(spec.target.name, y_train)
    report = {"complete": True, "seed": spec.seed, "n_train": len(idx_train),
              "n_test": len(idx_test), "features": sum(int(np.prod(b["shape"][1:])) for b in blocks),
              "target_names": target_names, "n_targets": len(target_names),
              "scoring": scoring, "scoring_target_space": spec.search.target_space,
              "best_score": float(search_result.best_score_), "cv_objective_error": float(np.mean(errors)),
              "cv_fold_errors": errors.tolist(),
              "cv_mae": float(np.mean(errors)) if scoring == "neg_mean_absolute_error" and spec.search.target_space == "original" else None,
              "cv_transformed_mae": float(np.mean(errors)) if scoring == "neg_mean_absolute_error" and spec.search.target_space == "transformed" else None,
              "cv_fold_std": float(np.std(errors, ddof=1)) if len(errors) > 1 else None,
              **test_summary, "best_params": search_result.best_params_,
              "training_target_mean": np.mean(y_train, axis=0),
              "training_target_median": np.median(y_train, axis=0),
              "elapsed_seconds": elapsed_seconds, "training_seconds": training_seconds,
              "warmup": warmup, "training_stage_seconds": stage_timings,
              "held_out_evaluation": {"prediction_batch_size": spec.execution.prediction_batch_size,
                                      "metric_rows": len(idx_test), "prediction_rows": len(idx_test),
                                      "plot_rows": min(len(idx_test), spec.reporting.plot_max_samples) if spec.reporting.render_plots else 0,
                                      "plot_sampling": "deterministic evenly spaced rows" if spec.reporting.render_plots else None},
              "descriptor_blocks": blocks, "target": array_record(spec.target.path),
              "runtime": runtime,
              "artifacts": {name: array_record(output / name) for name in
                            ("fold_val_idx.npy", "test_idx.npy", "validation_folds.npz",
                             "y_predictions.npy", "y_true.npy", "alpha.npy", "gammas.npy", "kernel_weights.npy")}}
    if stage_timings is not None:
        report["training_unattributed_seconds"] = training_seconds - sum(stage_timings.values())
    if phase_profile is not None:
        report["phase_profile"] = phase_profile
    report["search_config"] = spec.search.model_dump(mode="json")
    readout = getattr(getattr(search_result, "best_estimator_", None), "readout_", None)
    if readout is not None:
        report["target_readout"] = readout.record()
        write_immutable(output/"target_readout.json", json.dumps(readout.record(), indent=2, allow_nan=False)+"\n")
        report["artifacts"]["target_readout.json"] = file_record(output/"target_readout.json")
        if spec.execution.distance_cache.enabled:
            report["artifacts"]["target_readout_cv.json"] = file_record(output/"target_readout_cv.json")
    transformer = getattr(getattr(search_result, "best_estimator_", None), "transformer_", None)
    if transformer is not None:
        report["target_transform"] = {
            "normalization": spec.target.normalization,
            **fitted_target_record(transformer),
            "fit_scope": "final outer-training/CV pool only",
            "power_parameter_estimation": "marginal maximum likelihood; independently fitted on each CV training fold",
        }
        if spec.target.normalization == "yeojohnson_bounded_standard":
            report["target_transform"]["power_parameter_estimation"] = (
                "marginal maximum likelihood constrained to closed [0, 2], including endpoints; "
                "independently fitted on each CV training fold"
            )
        if spec.target.normalization in {"asinh_iqr_standard", "asinh_median_iqr_standard", "signed_log_iqr_standard"}:
            report["target_transform"].pop("power_parameter_estimation")
            report["target_transform"]["scale_parameter_estimation"] = (
                "training IQR (linear quartiles), zero-IQR fallback to population std then 1; "
                "independently fitted on each CV training fold; no parameter search"
            )
        elif spec.target.normalization in {"signed_sqrt_standard", "cbrt_standard"}:
            report["target_transform"].pop("power_parameter_estimation")
            report["target_transform"]["parameter_estimation"] = (
                "fixed transform; standardizer independently fitted on each CV training fold; no parameter search"
            )
    report["optimizer_seed"] = spec.search.seed if spec.search.seed is not None else spec.seed
    evidence = getattr(search_result, "search_evidence_", None)
    if evidence is not None:
        report["search_evidence"] = evidence
        for name in ("search_history.jsonl", "search_summary.json"):
            report["artifacts"][name] = file_record(output / name)
        for path in sorted((output / "kernel_contribution_searches").glob("*/*")):
            if path.name in {"search_history.jsonl", "search_summary.json"}:
                report["artifacts"][str(path.relative_to(output))] = file_record(path)
    regressor = getattr(getattr(search_result, "best_estimator_", None), "regressor_", None)
    if spec.model.mtl_mode == "coupled":
        model = getattr(regressor, "model_", regressor)
        task_kernel = model.task_kernel_
        report["multi_target"] = {
            "mode": "coupled", "strength": search_result.best_params_["regressor__task_coupling"],
            "target_names": target_names,
            "task_kernel": (np.eye(len(target_names)) if task_kernel is None else task_kernel).tolist(),
            "fit_scope": "outer training/CV pool, after target transform and optional baseline",
        }
    transformed_counts = getattr(regressor, "transformed_feature_counts_", None)
    if transformed_counts is not None:
        report["kernel_features"] = sum(transformed_counts)
        report["transformed_feature_counts"] = transformed_counts
    if kernel_alignment is not None:
        from composite_krr.reporting.alignment import (
            ARTIFACT_NAMES,
            TARGET_ARTIFACT_NAMES,
        )
        report["kernel_alignment"] = kernel_alignment
        alignment_artifacts = ARTIFACT_NAMES + (TARGET_ARTIFACT_NAMES if kernel_alignment.get("include_target") else ())
        for name in alignment_artifacts:
            if name.endswith(".png") and not spec.reporting.render_plots:
                continue
            path = output / name
            report["artifacts"][name] = array_record(path) if path.suffix == ".npy" else file_record(path)
    baseline = getattr(regressor, "linear_baseline_", None)
    if baseline is not None:
        report["linear_baseline"] = {"descriptor_id": spec.model.linear_baseline,
                                     "target_space": "fold-fitted target transformation",
                                     "fit": "centered least squares with intercept; training samples only"}
        for name, array in zip(("linear_baseline_coefficients.npy", "linear_baseline_intercept.npy"), baseline):
            np.save(output / name, array)
            report["artifacts"][name] = array_record(output / name)
    if spec.reporting.save_model:
        import pickle

        # A failed serialization must not leave a completion marker. Never
        # unpickle these objects during verification, indexing or plotting.
        model_path = output / "model.pkl"
        with model_path.open("xb") as stream:
            pickle.dump({"estimator": search_result.best_estimator_,
                         "configuration": spec.model_dump(mode="json"),
                         "target_names": target_names}, stream, protocol=5)
        report["artifacts"][model_path.name] = file_record(model_path)
    write_immutable(output / "run_metrics.json", json.dumps(report, indent=2, default=json_value, allow_nan=False) + "\n")
