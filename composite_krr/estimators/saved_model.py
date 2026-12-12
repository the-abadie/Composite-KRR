"""Inference from saved exact-KRR coefficients, without solving or searching again."""
import numpy as np

from composite_krr.backends.numpy_solver import CompositeKRR, KernelComponent
from composite_krr.data.preprocessing import (
    descriptor_preprocessing,
    make_data_preprocessor,
    make_target_preprocessor,
)
from composite_krr.kernels.metrics import apply_maps, fit_maps
from composite_krr.kernels.mixing import resolve_kernel_products, term_blocks


class SavedExactModel:
    """Rebuild training-only transforms around an existing exact solution.

    Callers must verify the source artifacts and reproduce saved predictions before
    treating external predictions as valid. PCA and linear baselines are rejected
    because their fitted state is not fully captured by the coefficient artifact.
    """

    def __init__(self, spec, train_blocks, train_targets, coefficients, gammas,
                 weights, alpha, *, backend="numpy", device="cpu", kernel_types=None, kernel_blocks=None):
        if spec.model.backend != "exact" or spec.model.linear_baseline is not None:
            raise ValueError("Saved inference requires exact KRR without a linear baseline")
        if spec.target.readout is not None:
            raise ValueError("Saved inference for extensive target readouts requires their fitted reference state and is not supported yet")
        if any(d.pca_components is not None for d in spec.descriptors):
            raise ValueError("Saved inference requires descriptors without PCA")
        if backend not in {"numpy", "pytorch"}:
            raise ValueError("backend must be numpy or pytorch")
        self.dtype = np.dtype(spec.execution.dtype)
        y = np.asarray(train_targets, dtype=self.dtype)
        if y.ndim not in (1, 2) or not y.size or not np.isfinite(y).all():
            raise ValueError("Saved inference requires finite scalar or multi-output targets")
        self.scalar_target = y.ndim == 1
        targets = y.reshape(len(y), -1)
        coef = np.asarray(coefficients, dtype=self.dtype)
        if coef.ndim == 1:
            coef = coef[:, None]
        if coef.shape != targets.shape or not np.isfinite(coef).all():
            raise ValueError("Invalid saved coefficients")
        names = [d.id for d in spec.descriptors]
        mixture = spec.search.paired_optimizer == "g3" or (spec.search.paired_optimizer or "").startswith("g4")
        if mixture and kernel_blocks is None:
            raise ValueError("Pass the fitted regressor__kernel_blocks for G3/G4.")
        self.blocks = term_blocks(kernel_blocks, len(names))
        if kernel_blocks is not None and spec.kernel_products:
            raise ValueError("Term mappings require additive kernels.")
        names = [names[i] for i in self.blocks]
        products = resolve_kernel_products(
            [[names.index(n) for n in term] for term in spec.kernel_products], len(names)
        )
        gammas = np.asarray(gammas, dtype=float)
        weights = np.asarray(weights, dtype=float)
        if gammas.shape != (len(names),) or weights.shape != (len(names) + len(products),):
            raise ValueError("Saved parameter counts differ from the configuration")
        if not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0:
            raise ValueError("Invalid saved kernel weights")
        # runner.py always uses normalize_kernel_weights=True.
        weights = weights / weights.sum()
        if kernel_types is None:
            if mixture or spec.search.kernel_family_cv or spec.search.paired_optimizer in ("g2", "g25"):
                raise ValueError("Pass the fitted regressor__kernel_types from run_metrics.json for kernel-family CV.")
            kernel_types = [d.kernel for d in spec.descriptors]
        components = [KernelComponent(name, float(g), float(w), family)
                      for name, g, w, family in zip(names, gammas, weights[:len(names)], kernel_types, strict=True)]
        self.model = CompositeKRR(components, float(alpha), self.dtype, products,
                                  weights[len(names):].tolist())
        if len(train_blocks) != len(spec.descriptors):
            raise ValueError("Training block count differs from the configuration")
        self.transforms = []
        self.train_blocks = []
        for d, block in zip(spec.descriptors, train_blocks, strict=True):
            block = np.asarray(block, dtype=self.dtype).reshape(len(y), -1)
            if not np.isfinite(block).all():
                raise ValueError("Non-finite training descriptors")
            transform = make_data_preprocessor(descriptor_preprocessing(d))
            self.train_blocks.append(np.asarray(transform.fit_transform(block), dtype=self.dtype))
            self.transforms.append(transform)
        self.input_widths = [block.shape[1] for block in self.train_blocks]
        self.metric_maps = fit_maps(self.train_blocks, self.blocks, kernel_types)
        self.train_blocks = apply_maps(train_blocks, self.train_blocks, self.blocks, self.metric_maps)
        self.target_transform = make_target_preprocessor(spec.target.normalization, smooth_inverse=spec.target.smooth_inverse)
        self.target_transform.fit(targets)
        self.coefficients = coef
        self.backend = backend
        if backend == "pytorch":
            from composite_krr.backends.torch_runtime import resolve_torch
            self.torch, self.torch_dtype, self.device = resolve_torch(dtype=self.dtype, device=device)
            self.train_tensors = [self.torch.as_tensor(b, dtype=self.torch_dtype, device=self.device)
                                  for b in self.train_blocks]
            self.coef_tensor = self.torch.as_tensor(coef, dtype=self.torch_dtype, device=self.device)

    def predict(self, blocks):
        if len(blocks) != len(self.transforms):
            raise ValueError("Evaluation block count differs from the configuration")
        n = len(blocks[0])
        transformed = []
        for transform, block, width in zip(self.transforms, blocks, self.input_widths, strict=True):
            block = np.asarray(block, dtype=self.dtype)
            if len(block) != n or not n:
                raise ValueError("Evaluation blocks must have the same nonzero sample count")
            block = block.reshape(n, -1)
            if not np.isfinite(block).all():
                raise ValueError("Invalid evaluation descriptors")
            values = np.asarray(transform.transform(block), dtype=self.dtype)
            if values.shape[1] != width:
                raise ValueError("Invalid transformed evaluation descriptor width")
            transformed.append(values)
        transformed = apply_maps(blocks, transformed, self.blocks, self.metric_maps)
        if self.backend == "numpy":
            pred = self.model._composite_kernel(transformed, self.train_blocks) @ self.coefficients
        else:
            from composite_krr.backends.torch_solver import _composite_kernel_torch
            with self.torch.no_grad():
                tensors = [self.torch.as_tensor(b, dtype=self.torch_dtype, device=self.device)
                           for b in transformed]
                kernel = _composite_kernel_torch(
                    tensors, self.train_tensors, self.model.components, torch=self.torch,
                    kernel_products=self.model.kernel_products, product_weights=self.model.product_weights,
                )
                pred = (kernel @ self.coef_tensor).cpu().numpy()
        pred = self.target_transform.inverse_transform(pred)
        if not np.isfinite(pred).all():
            raise ValueError("Non-finite saved-model predictions")
        return pred.ravel() if getattr(self, "scalar_target", True) else pred
