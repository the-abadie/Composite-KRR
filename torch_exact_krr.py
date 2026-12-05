from __future__ import annotations

import logging

import numpy as np
from numpy.typing import ArrayLike, NDArray

from class_CompositeKRR import KernelComponent
from composite_krr.torch_runtime import resolve_torch as _resolve_torch
from kernels import distance_spec_for_kernel, radial_torch
from composite_krr.task_kernel import fit_task_kernel, solve_task_kernel
from kernel_mixing import mix_kernel_terms, resolve_kernel_products, validate_kernel_parameters
from target_utils import as_target_array, as_target_matrix, maybe_squeeze_single_target


logger = logging.getLogger("torch-exact-krr")


class CompositeTorchKRR:
    def __init__(
        self,
        *,
        components: list[KernelComponent],
        alpha: float,
        dtype: np.dtype | type | str = np.float64,
        device: str | None = "auto",
        predict_batch_size: int = 2048,
        kernel_products=None,
        product_weights=None,
        task_coupling=0.0,
    ):
        if alpha <= 0:
            raise ValueError(f"alpha must be positive, got {alpha}.")
        if type(predict_batch_size) is not int or predict_batch_size <= 0:
            raise ValueError("predict_batch_size must be a positive int.")

        self.components = list(components) if components is not None else []
        self.alpha = alpha
        self.task_coupling = task_coupling
        self.dtype = np.dtype(dtype)
        self.device = device
        self.predict_batch_size = predict_batch_size
        self.kernel_products = resolve_kernel_products(kernel_products, len(self.components))
        self.product_weights = (
            [1.0] * len(self.kernel_products) if product_weights is None else list(product_weights)
        )
        validate_kernel_parameters(
            [c.gamma for c in self.components],
            [c.kernel_weight for c in self.components] + self.product_weights,
            len(self.components), self.kernel_products,
        )

    def fit(self, X_blocks: list[NDArray], y: ArrayLike):
        torch, torch_dtype, torch_device = _resolve_torch(
            dtype=self.dtype,
            device=self.device,
        )
        y_array = as_target_array(y, dtype=self.dtype)
        y_matrix = as_target_matrix(y_array, dtype=self.dtype)
        n_samples = y_matrix.shape[0]
        if n_samples == 0:
            raise ValueError("Cannot fit CompositeTorchKRR with zero samples.")

        X_train_blocks = self._prepare_blocks(X_blocks, n_samples=n_samples)
        X_train_tensors = [
            torch.as_tensor(block, dtype=torch_dtype, device=torch_device)
            for block in X_train_blocks
        ]
        y_tensor = torch.as_tensor(y_matrix, dtype=torch_dtype, device=torch_device)

        with torch.no_grad():
            K = _training_kernel_torch(
                X_train_tensors,
                self.components,
                kernel_products=self.kernel_products,
                product_weights=self.product_weights,
                torch=torch,
            )
            self.task_kernel_ = fit_task_kernel(y_matrix, self.task_coupling)
            if self.task_kernel_ is None:
                K.diagonal().add_(float(self.alpha))
                factor, info = torch.linalg.cholesky_ex(
                    K,
                    upper=False,
                    check_errors=False,
                )
                if bool(torch.any(info != 0).item()):
                    raise np.linalg.LinAlgError(
                        "PyTorch Cholesky factorization failed for final exact KRR fit."
                    )
                dual_coef = torch.cholesky_solve(y_tensor, factor, upper=False)
            else:
                dual_coef = solve_task_kernel(K, y_tensor, self.alpha, self.task_kernel_)

        self.X_train_tensors_ = X_train_tensors
        self.dual_coef_tensor_ = dual_coef
        self.target_was_1d_ = y_array.ndim == 1
        self.torch_dtype_ = torch_dtype
        self.torch_device_ = torch_device
        self.torch_ = torch

        return self

    def predict(self, X_blocks: list[NDArray]) -> NDArray:
        if not hasattr(self, "dual_coef_tensor_"):
            raise ValueError("CompositeTorchKRR has not been fitted.")

        X_eval_blocks = self._prepare_blocks(X_blocks)
        n_eval = X_eval_blocks[0].shape[0]
        y_pred = np.empty(
            (n_eval, int(self.dual_coef_tensor_.shape[1])),
            dtype=self.dtype,
        )

        torch = self.torch_
        with torch.no_grad():
            for start in range(0, n_eval, self.predict_batch_size):
                stop = min(start + self.predict_batch_size, n_eval)
                X_batch_tensors = [
                    torch.as_tensor(
                        block[start:stop],
                        dtype=self.torch_dtype_,
                        device=self.torch_device_,
                    )
                    for block in X_eval_blocks
                ]
                K_eval = _composite_kernel_torch(
                    X_batch_tensors,
                    self.X_train_tensors_,
                    self.components,
                    kernel_products=self.kernel_products,
                    product_weights=self.product_weights,
                    torch=torch,
                )
                batch_pred = K_eval @ self.dual_coef_tensor_
                del K_eval
                y_pred[start:stop] = batch_pred.detach().cpu().numpy()

        return maybe_squeeze_single_target(y_pred, squeeze=self.target_was_1d_)

    def _prepare_blocks(
        self,
        X_blocks: list[NDArray],
        n_samples: int | None = None,
    ) -> list[NDArray]:
        if X_blocks is None:
            raise ValueError("X_blocks must be a sequence of descriptor blocks.")

        X_blocks = list(X_blocks)
        if len(X_blocks) != len(self.components):
            raise ValueError(
                f"Expected {len(self.components)} descriptor blocks, "
                f"got {len(X_blocks)}."
            )
        if not X_blocks:
            raise ValueError("At least one descriptor block is required.")

        prepared_blocks = []
        expected_n_samples = n_samples
        for component, X in zip(self.components, X_blocks):
            X = np.asarray(X, dtype=self.dtype)
            if X.ndim == 0:
                raise ValueError(
                    f"Descriptor block {component.name} must have a sample axis."
                )
            if expected_n_samples is None:
                expected_n_samples = X.shape[0]
            elif X.shape[0] != expected_n_samples:
                raise ValueError(
                    f"Descriptor block {component.name} has {X.shape[0]} samples, "
                    f"but expected {expected_n_samples}."
                )
            prepared_blocks.append(X.reshape(X.shape[0], -1))

        return prepared_blocks


def _training_kernel_torch(blocks, components, *, torch, kernel_products, product_weights):
    options = dict(torch=torch, kernel_products=kernel_products, product_weights=product_weights)
    n = blocks[0].shape[0]
    rows = 256
    # Pure RBF fits keep their original GEMM shape and rounding, which can
    # matter when solving an ill-conditioned Gram matrix.
    if not blocks[0].is_cuda or n <= rows or all(
        distance_spec_for_kernel(c.kernel_type).kernel_type == "rbf" for c in components
    ):
        return _composite_kernel_torch(blocks, blocks, components, **options)

    # Every base kernel, and therefore every weighted product, is symmetric.
    # Keep product factors only for this slab, then mirror its off-diagonal part.
    gram = blocks[0].new_empty((n, n))
    for start in range(0, n, rows):
        stop = min(start + rows, n)
        slab = _composite_kernel_torch(
            [block[start:stop] for block in blocks], [block[:stop] for block in blocks],
            components, **options,
        )
        gram[start:stop, :stop] = slab
        gram[:start, start:stop] = slab[:, :start].T
        del slab
    return gram


def _composite_kernel_torch(
    X_left_blocks,
    X_right_blocks,
    components: list[KernelComponent],
    *,
    torch,
    kernel_products=(),
    product_weights=(),
):
    if not kernel_products:
        total = None
        for component, kernel in _base_kernels_torch(
            X_left_blocks, X_right_blocks, components, torch=torch, skip_zero=True
        ):
            if total is None:
                total = kernel.mul_(float(component.kernel_weight))
            else:
                total.add_(kernel, alpha=float(component.kernel_weight))
            del kernel
        if total is None:
            return X_left_blocks[0].new_zeros((len(X_left_blocks[0]), len(X_right_blocks[0])))
        return total
    # A base with zero additive weight can still be a product factor.
    bases = _base_kernels_torch(X_left_blocks, X_right_blocks, components, torch=torch)
    return mix_kernel_terms(
        (kernel for _, kernel in bases),
        [c.kernel_weight for c in components] + list(product_weights),
        kernel_products,
    )


def _base_kernels_torch(X_left_blocks, X_right_blocks, components, *, torch, skip_zero=False):
    for component, X_left, X_right in zip(
        components,
        X_left_blocks,
        X_right_blocks,
    ):
        if X_left.shape[1] != X_right.shape[1]:
            raise ValueError(
                f"Descriptor block {component.name} has incompatible feature "
                f"counts: {X_left.shape[1]} and {X_right.shape[1]}."
            )

        if skip_zero and component.kernel_weight == 0:
            continue
        yield component, _kernel_component_torch(
            X_left,
            X_right,
            component=component,
            torch=torch,
        )


def _kernel_component_torch(X_left, X_right, *, component: KernelComponent, torch):
    spec = distance_spec_for_kernel(component.kernel_type)
    if spec.squared:
        kernel = _squared_euclidean_distance(X_left, X_right, torch=torch)
    elif spec.kernel_type == "laplacian":
        kernel = torch.cdist(X_left, X_right, p=1)
    else:
        raise ValueError(
            f'Unsupported PyTorch exact kernel "{component.kernel_type}".'
        )

    return radial_torch(kernel, float(component.gamma), spec.kernel_type, out=kernel)


def _squared_euclidean_distance(X_left, X_right, *, torch):
    left_norms = torch.sum(X_left * X_left, dim=1, keepdim=True)
    right_norms = left_norms.T if X_left is X_right else torch.sum(X_right * X_right, dim=1)[None, :]
    distances = X_left @ X_right.T
    distances.mul_(-2.0)
    distances.add_(left_norms)
    distances.add_(right_norms)
    return distances.clamp_(min=0.0)
