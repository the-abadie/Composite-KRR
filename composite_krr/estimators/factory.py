from sklearn.compose import TransformedTargetRegressor

from composite_krr.data import preprocessing as preprocess
from composite_krr.estimators import CompositeKRREstimator, CompositeNystromKRREstimator


def normalize_krr_backend(backend: str) -> str:
    backend = str(backend).lower()
    if backend in {"exact", "dense"}:
        return "exact"
    if backend in {"nystrom", "nyström"}:
        return "nystrom"
    raise ValueError('KRR backend must be "exact" or "nystrom".')


def make_composite_krr_regressor(
    *,
    krr_backend: str,
    names,
    kernel_types,
    kernel_products=None,
    normalizations,
    pca_components,
    pca_whiten,
    normalize_kernel_weights: bool,
    compute_dtype,
    nystrom_n_landmarks: int = 2048,
    nystrom_landmark_selection: str = "random",
    random_state=None,
    nystrom_backend: str = "numpy",
    pytorch_device: str | None = "auto",
    pytorch_predict_batch_size: int = 2048,
    nystrom_batch_size: int = 2048,
    nystrom_eigenvalue_floor: float = 1e-12,
    linear_baseline=None,
    task_coupling=0.0,
):
    backend = normalize_krr_backend(krr_backend)
    if backend == "exact":
        return CompositeKRREstimator(
            names=names,
            kernel_types=kernel_types,
            kernel_products=kernel_products,
            normalizations=normalizations,
            pca_components=pca_components,
            pca_whiten=pca_whiten,
            normalize_kernel_weights=normalize_kernel_weights,
            compute_dtype=compute_dtype,
            backend=nystrom_backend,
            pytorch_device=pytorch_device,
            pytorch_predict_batch_size=pytorch_predict_batch_size,
            linear_baseline=linear_baseline,
            task_coupling=task_coupling,
        )

    if linear_baseline is not None:
        raise ValueError("Linear baseline currently requires exact KRR")
    return CompositeNystromKRREstimator(
        names=names,
        kernel_types=kernel_types,
        kernel_products=kernel_products,
        normalizations=normalizations,
        pca_components=pca_components,
        pca_whiten=pca_whiten,
        normalize_kernel_weights=normalize_kernel_weights,
        compute_dtype=compute_dtype,
        n_landmarks=nystrom_n_landmarks,
        task_coupling=task_coupling,
        landmark_selection=nystrom_landmark_selection,
        random_state=random_state,
        backend=nystrom_backend,
        pytorch_device=pytorch_device,
        batch_size=nystrom_batch_size,
        eigenvalue_floor=nystrom_eigenvalue_floor,
    )


def nystrom_options(spec):
    """Use identical device, landmark and seed settings for ablation fits."""
    return dict(
        nystrom_n_landmarks=spec.model.nystrom.n_landmarks,
        nystrom_landmark_selection=spec.model.nystrom.landmark_selection,
        random_state=spec.seed,
        nystrom_backend=spec.execution.backend,
        pytorch_device=spec.execution.torch.device,
        pytorch_predict_batch_size=spec.execution.torch.predict_batch_size,
        nystrom_batch_size=spec.model.nystrom.batch_size,
        nystrom_eigenvalue_floor=spec.model.nystrom.eigenvalue_floor,
    )


def make_run_estimator(spec, names, products, normalizations):
    """Wrap the configured regressor with its fold-fitted target transform."""
    base_estimator = make_composite_krr_regressor(
        krr_backend=spec.model.backend,
        names=names,
        kernel_types=[d.kernel for d in spec.descriptors],
        kernel_products=products,
        normalizations=normalizations,
        pca_components=[d.pca_components for d in spec.descriptors],
        pca_whiten=[d.pca_whiten for d in spec.descriptors],
        normalize_kernel_weights=True,
        compute_dtype=spec.execution.dtype,
        **nystrom_options(spec),
        linear_baseline=spec.model.linear_baseline,
    )
    estimator_type = TransformedTargetRegressor
    readout_settings = {}
    if spec.target.readout is not None:
        from composite_krr.data.readout import ExtensiveTargetRegressor
        estimator_type = ExtensiveTargetRegressor
        readout_settings["readout"] = spec.target.readout.model_dump(mode="json")
    return estimator_type(
        regressor=base_estimator,
        transformer=preprocess.make_target_preprocessor(spec.target.normalization, smooth_inverse=spec.target.smooth_inverse),
        **readout_settings,
    )
