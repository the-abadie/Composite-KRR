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
