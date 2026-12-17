"""The versioned configuration model; defaults and JSON Schema live here."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Literal, get_args

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    field_validator,
    model_validator,
)

PositiveInt = Annotated[StrictInt, Field(gt=0)]
NonnegativeInt = Annotated[StrictInt, Field(ge=0)]
PositiveFloat = Annotated[float, Field(gt=0, allow_inf_nan=False)]
NonnegativeFloat = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Seed = Annotated[StrictInt, Field(ge=0, le=2**32 - 1)]
Fraction = Annotated[float, Field(gt=0, lt=1, allow_inf_nan=False)]
UnitFraction = Annotated[float, Field(gt=0, le=1, allow_inf_nan=False)]
Text = Annotated[str, Field(min_length=1)]
TemplatePreset = Literal["kite-1.0", "kite-1.1", "kite-1.2", "staged-bayes"]
Bounds = Annotated[list[PositiveFloat], Field(min_length=2, max_length=2)]
PCAComponents = PositiveInt | Fraction | Literal["mle"] | None
DistanceKernel = Literal["rbf", "laplacian", "matern32", "matern52", "rational_quadratic"]
KernelType = Literal[DistanceKernel, "linear", "poly", "polynomial", "sigmoid", "cosine", "chi2", "additive_chi2"]


def family_search_options(initial, candidates):
    options = ("rbf", "laplacian") if candidates is None else tuple(candidates)
    if len(options) < 2 or len(set(options)) != len(options) or not set(options) <= set(get_args(DistanceKernel)):
        raise ValueError("kernel_family_candidates requires at least two distinct distance kernels.")
    if not set(initial) <= set(options):
        raise ValueError("Include every starting descriptor kernel in search.kernel_family_candidates.")
    return options


class ConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, validate_default=True, allow_inf_nan=False)


class SpatialDCTConfig(ConfigModel):
    block_size: PositiveInt = Field(description="Spatial bins per contiguous channel before DCT-II.")
    n_components: PositiveInt = Field(description="Retained orthonormal DCT-II modes per channel.")
    post_normalization: Literal["none", "standard"] = Field(default="none", description="Optional training-fold coefficient standardization after DCT truncation.")

    @model_validator(mode="after")
    def valid_width(self):
        if self.n_components > self.block_size:
            raise ValueError("spatial_dct.n_components cannot exceed block_size.")
        return self


class SpatialFFTConfig(ConfigModel):
    block_size: PositiveInt = Field(description="Spatial bins per contiguous channel before orthonormal real FFT.")
    n_frequencies: PositiveInt = Field(description="Retained nonnegative frequencies per channel, including DC.")
    post_normalization: Literal["none", "standard"] = Field(default="none", description="Optional training-fold scaling of retained packed Fourier coordinates.")

    @model_validator(mode="after")
    def valid_width(self):
        if self.n_frequencies > self.block_size // 2 + 1:
            raise ValueError("spatial_fft.n_frequencies exceeds the real FFT frequency count.")
        return self


class DescriptorConfig(ConfigModel):
    id: Text = Field(description="Unique descriptor name used by kernel_products.")
    path: Text = Field(description="NPY file or compressed-shard JSON manifest; relative paths are relative to this configuration file.")
    archive_key: Text | None = Field(default=None, description="Array or virtual concatenation key in a descriptor shard manifest.")
    normalization: Literal["none", "passthrough", "standard", "log_standard"] = "standard"
    clip_sigma: PositiveFloat | None = Field(default=None, exclude_if=lambda value: value is None,
        description="Symmetric cap in training standard deviations after standard scaling, before spatial transforms or PCA.")
    kernel: KernelType = "rbf"
    pca_components: PCAComponents = None
    pca_whiten: bool = False
    spatial_dct: SpatialDCTConfig | None = Field(default=None, description="Fixed channel-wise DCT after fold-fitted normalization, optional fold-fitted coefficient scaling, then optional PCA.")
    spatial_fft: SpatialFFTConfig | None = Field(default=None, description="Fixed channel-wise orthonormal FFT after fold-fitted normalization; complex coordinates share the descriptor kernel.")

    @model_validator(mode="after")
    def validate_preprocessing(self):
        if self.clip_sigma is not None and self.normalization != "standard":
            raise ValueError("clip_sigma requires standard descriptor normalization.")
        if self.spatial_dct is not None and self.spatial_fft is not None:
            raise ValueError("Choose only one of spatial_dct and spatial_fft.")
        return self


class ExtensiveReadoutConfig(ConfigModel):
    descriptor: Text = Field(description="Raw composition descriptor ID; other blocks and kernels are unchanged.")
    size_column: NonnegativeInt = Field(default=0, description="Positive integer atom-count column; excluded from elemental baseline design.")
    elemental_baseline: Literal["none", "counts", "fractions"] = Field(default="none", description="Training-only, through-origin elemental least squares on all remaining columns; fractions are multiplied by N first.")
    per_atom: bool = Field(default=False, description="Divide residual target by atom count before target normalization; reconstruct original energy units before CV scoring and prediction.")

    @model_validator(mode="after")
    def nontrivial_readout(self):
        if not self.per_atom and self.elemental_baseline == "none":
            raise ValueError("An extensive readout must enable per_atom or an elemental_baseline.")
        return self


class TargetConfig(ConfigModel):
    path: Text
    name: Text | Annotated[list[Text], Field(min_length=1)] = "target"
    normalization: Literal["none", "standard", "log", "log1p", "log_standard", "log1p_standard", "boxcox_standard", "yeojohnson_standard", "yeojohnson_bounded_standard", "negate_log_standard", "negate_boxcox_standard", "asinh_iqr_standard", "signed_sqrt_standard", "cbrt_standard", "signed_log_iqr_standard", "asinh_median_iqr_standard"] = "standard"
    smooth_inverse: bool = Field(default=False, exclude_if=lambda value: not value,
        description="Limit bounded Yeo–Johnson extrapolation with a one-SD tanh tail on each side.")
    yeojohnson_bounds: list[float] | None = Field(default=None, exclude_if=lambda value: value is None,
        description="Explicit bounds for bounded Yeo–Johnson. This engine supports [0, 2].")
    readout: ExtensiveReadoutConfig | None = Field(default=None, exclude_if=lambda value: value is None,
        description="Optional training-only elemental reference and/or per-atom target readout, applied before target normalization.")


    @model_validator(mode="after")
    def bounded_power(self):
        if self.smooth_inverse and (self.normalization != "yeojohnson_bounded_standard"
                                    or self.yeojohnson_bounds != [0., 2.]):
            raise ValueError("smooth_inverse requires bounded Yeo–Johnson with explicit [0, 2] bounds.")
        if self.yeojohnson_bounds is not None and (
                self.normalization != "yeojohnson_bounded_standard" or self.yeojohnson_bounds != [0., 2.]):
            raise ValueError("Explicit yeojohnson_bounds require bounded Yeo–Johnson with [0, 2].")
        return self


class RandomSplit(ConfigModel):
    mode: Literal["random"] = "random"
    n_samples: PositiveInt | None = Field(default=None, description="Total sample pool; null uses all samples.")
    n_train: PositiveInt | None = Field(default=None, description="Training plus CV pool size; exclusive with train_fraction.")
    train_fraction: Fraction | None = None
    n_folds: Annotated[StrictInt, Field(ge=2)] = 5
    stratify: bool = False
    n_strata: PositiveInt = 5

    @model_validator(mode="after")
    def consistent_counts(self):
        if (self.n_train is None) == (self.train_fraction is None):
            raise ValueError("Specify exactly one of split.n_train or split.train_fraction.")
        n_train = self.training_count(self.n_samples) if self.n_samples is not None else self.n_train
        if n_train is not None:
            if n_train < self.n_folds:
                raise ValueError("split training count must be at least n_folds.")
            if self.n_samples is not None and n_train >= self.n_samples:
                raise ValueError("split must leave at least one held-out test sample.")
            if self.stratify and self.n_strata > n_train:
                raise ValueError("split.n_strata cannot exceed the training count.")
        return self

    def training_count(self, pool_size: int) -> int:
        return self.n_train if self.n_train is not None else int(pool_size * self.train_fraction)


class PredefinedSplitConfig(ConfigModel):
    mode: Literal["predefined"]
    train_indices: Text
    validation_folds: Text
    test_indices: Text


class NystromConfig(ConfigModel):
    n_landmarks: PositiveInt = 2048
    landmark_selection: Literal["random", "first"] = "random"
    batch_size: PositiveInt = 2048
    eigenvalue_floor: Annotated[float, Field(ge=0)] = 1e-12


class ModelConfig(ConfigModel):
    backend: Literal["exact", "nystrom"] = "exact"
    nystrom: NystromConfig = Field(default_factory=NystromConfig)
    mtl_mode: Literal["shared_kernel", "coupled"] = Field(default="shared_kernel", description="Multi-target model; coupled selects task correlation shrinkage by inner CV.")
    linear_baseline: Text | None = Field(default=None, description="Descriptor ID for a fold-fitted affine baseline; exact KRR fits residuals.")


class RandomSearchConfig(ConfigModel):
    stage1: PositiveInt = 200
    stage2: PositiveInt = 200
    stage3: NonnegativeInt = 50


class TPESamplerConfig(ConfigModel):
    multivariate: bool = True
    group: bool = False
    n_startup_trials: NonnegativeInt = 10
    n_ei_candidates: PositiveInt = 24
    constant_liar: bool = False
    consider_endpoints: bool = False
    consider_magic_clip: bool = True
    prior_weight: PositiveFloat = 1.0

    @model_validator(mode="after")
    def grouping_requires_multivariate(self):
        if self.group and not self.multivariate:
            raise ValueError("TPE group requires multivariate=true.")
        return self


class BayesianConfig(ConfigModel):
    trials: NonnegativeInt = 200
    rounds: PositiveInt = Field(default=4, description="Split the total trial cap across fresh local Bayesian rounds; one reproduces the historical single-box search.")
    recenter: bool = Field(default=True, description="Move each new round's search box to the current-run incumbent. False restarts samplers in the original fixed box.")
    reuse_observations: bool = Field(default=True, description="Seed TPE with eligible completed CV observations from earlier stages/rounds of this same run; never imports another run.")
    timeout: PositiveFloat | None = None
    patience: PositiveInt | None = 75
    batch_size: NonnegativeInt = 1
    refine_decades: PositiveFloat = 0.6
    weight_logit_radius: PositiveFloat = 3.0
    min_delta_absolute: NonnegativeFloat = 0.0
    min_delta_relative: NonnegativeFloat = 0.0
    sampler: TPESamplerConfig = Field(default_factory=TPESamplerConfig)

    @model_validator(mode="after")
    def valid_round_budget(self):
        if self.trials and self.rounds > self.trials:
            raise ValueError("Bayesian rounds cannot exceed the positive total trial cap.")
        return self


class FamilySchedule(ConfigModel):
    """Two adaptive passes, interleaved with four local Bayesian rounds."""
    mode: Literal["alternating", "multistart"]
    first_trials: PositiveInt
    revisit_blocks: PositiveInt | None = None

    def continuous_budget(self, blocks, families, random, trials, rounds, timeout, patience):
        multi = self.mode == "multistart"
        if families != 5 or random[2] or rounds != 4 or timeout is not None or patience is not None:
            raise ValueError("Family schedules require five families, stage3=0, four rounds and null timeout/patience.")
        if multi and (self.revisit_blocks is not None or random[0] < 3 or random[1] % 3):
            raise ValueError("Multistart needs three starts, stage2 divisible by three and no revisit_blocks.")
        revisit = self.revisit_blocks or blocks
        if revisit > blocks:
            raise ValueError("revisit_blocks exceeds the number of descriptors.")
        dense = trials - 8 * (blocks + revisit)
        if self.first_trials < (1 if multi else 2) or dense - self.first_trials * (2 if multi else 1) < 2:
            raise ValueError("Insufficient continuous trials for all family schedule rounds.")
        return dense


class G4Budget(ConfigModel):
    screening_cache_bytes: NonnegativeInt = Field(default=0, exclude_if=lambda v: not v,
        description="Retained host distance bytes per search. Zero disables admission and cross-cycle reuse.")
    screening_cache_across_cycles: bool = Field(default=False, exclude_if=lambda v: not v,
        description="Keep the byte-limited alternate distance store across expansion screens in this search.")
    screening_cache_by_fold: bool = Field(default=False, exclude_if=lambda v: not v,
        description="Retain ordered folds independently under the same host byte limit.")
    screening_cache_policy: Literal["lru", "fixed"] = Field(default="lru", exclude_if=lambda v: v == "lru",
        description="Evict least recently used entries, or retain the first entries that fit and stream the rest.")
    prune_trial_weights: bool = Field(default=False,
        description="Zero weights below 1e-12 and renormalize each local CV trial, retaining weight gradients.")
    low_gain_stopping: bool = Field(default=True,
        description="After two or more cycles, stop if CV MAE falls by <0.25% this cycle or <0.50% in each of the last two.")
    final_diagnostic_screen: bool = Field(default=False,
        description="Check convergence at the cycle limit or a low-gain stop.")
    screening_strategy: Literal["s1", "s2", "s2b2", "b2", "b3"] | None = Field(
        default=None, exclude_if=lambda v: v is None,
        description="A6 screening experiment: five or eight extra metrics, optional repeated scales, or multiscale screening.")
    refinement_strategy: Literal["r1a", "r1b", "r2", "r3"] | None = Field(
        default=None, exclude_if=lambda v: v is None,
        description="A6 refinement experiment: centered SLSQP, scaled SLSQP, recovery or two branches.")
    admission_strategy: Literal["c1a", "c1b"] | None = Field(
        default=None, exclude_if=lambda v: v is None,
        description="Curvature ranking with zero (c1a) or safeguarded quadratic (c1b) initialization.")
    expansion_strategy: Literal["small_lr", "calibrated", "adaptive", "direct", "directional",
                                "decoupled", "alternating", "group_adaptive",
                                "decoupled_powers", "decoupled_groups"] | None = Field(
        default=None, exclude_if=lambda v: v is None, description="Override only H20 expansion refinement.")
    safeguard_expansion: bool = Field(default=False, exclude_if=lambda v: not v,
        description="Backtrack H20's first Adam proposal after adding screened terms.")
    metric_strategy: Literal["m1", "m2", "m3", "m4a", "m4c"] | None = Field(default=None, exclude_if=lambda v: v is None)
    wasserstein_channels: dict[Text, PositiveInt] = Field(default_factory=dict, exclude_if=lambda v: not v)
    alternative_restart: bool = Field(default=False, exclude_if=lambda v: not v,
        description="Replace the first repeated expansion start with one seeded perturbation, then stop on repetition.")
    starts: Annotated[StrictInt, Field(ge=2, le=8)] = 3
    initial_evaluations: Annotated[StrictInt, Field(ge=2)] = 160
    cycles: Annotated[StrictInt, Field(ge=2)] = 4
    cycle_evaluations: Annotated[StrictInt, Field(ge=2)] = 200

    @model_validator(mode="before")
    @classmethod
    def resolve_screening_cache(cls, data):
        # An explicit zero opts out even when the loaded preset enables both stages.
        if isinstance(data, Mapping) and (data.get("screening_cache_across_cycles") is True
                                         or data.get("screening_cache_by_fold") is True
                                         or data.get("screening_cache_policy") == "fixed"):
            if "screening_cache_bytes" not in data:
                raise ValueError("Screening reuse requires a positive screening_cache_bytes limit.")
            if data["screening_cache_bytes"] == 0 and data.get("screening_cache_policy", "lru") in ("lru", "fixed"):
                return {**data, "screening_cache_across_cycles": False, "screening_cache_by_fold": False,
                        "screening_cache_policy": "lru"}
        return data


class SearchConfig(ConfigModel):
    g4_budget: G4Budget | None = Field(default=None, exclude_if=lambda v: v is None)
    paired_optimizer: Literal["control", "g1", "g1_adaptive", "g2", "g25", "g3", "g4s", "g4a", "g4l",
                              "g4h", "g4h20", "g4rescue"] | None = Field(default=None, exclude_if=lambda v: v is None,
        description="G4 requires g4_budget. Earlier gradient arms use the sibling control time on the same device.")
    seed: Seed | None = Field(default=None, description="Optimizer seed; null inherits the run/split seed.")
    history_batch_size: PositiveInt = Field(default=32, description="Maximum cached candidates per durable history checkpoint; rounded up to the GPU candidate batch size.")
    gamma_prior_decades: PositiveFloat = 2.5
    refine_decades: PositiveFloat = 1.0
    top_k_padding_decades: PositiveFloat = 0.5
    stage3_weight_concentration: PositiveFloat = 25.0
    task_couplings: Annotated[list[Annotated[float, Field(ge=0, le=1)]], Field(min_length=1)] = Field(
        default_factory=lambda: [0., 0.25, 0.5, 0.75, 1.],
        description="Coupled MTL strengths, including zero (independent outputs at fixed kernel settings).",
    )

    @field_validator("task_couplings")
    @classmethod
    def coupling_grid(cls, values):
        if 0 not in values or len(values) != len(set(values)):
            raise ValueError("search.task_couplings must contain zero and have distinct strengths.")
        return values

    family_schedule: FamilySchedule | None = Field(default=None, exclude_if=lambda v: v is None,
        description="Optional adaptive family sweeps with interleaved refinement or three diverse starts.")
    kernel_family_cv: bool = Field(default=False, exclude_if=lambda value: not value,
        description="Use three Bayesian trial slots per alternative per descriptor for inner-CV family selection.")
    kernel_family_candidates: list[DistanceKernel] | None = Field(default=None, exclude_if=lambda v: v is None,
        description="Distinct families including all starting kernels. Defaults to rbf and laplacian.")
    alpha_bounds: Bounds = Field(default_factory=lambda: [1e-9, 1e2])
    gamma_bounds: Bounds | Annotated[list[Bounds], Field(min_length=1)] = Field(default_factory=lambda: [1e-9, 1e2])
    random: RandomSearchConfig = Field(default_factory=RandomSearchConfig)
    bayesian: BayesianConfig = Field(default_factory=BayesianConfig)
    top_k_fraction: UnitFraction = 0.25
    top_k_min_candidates: PositiveInt = 5
    gamma_prior_max_samples: PositiveInt | None = 5000
    scoring: Text = "neg_mean_absolute_error"
    target_space: Literal["original", "transformed"] = Field(default="original", description="Score in original units, or after the target transform fitted on each CV training fold.")

    @model_validator(mode="after")
    def increasing_bounds(self):
        gamma_bounds = self.gamma_bounds if isinstance(self.gamma_bounds[0], list) else [self.gamma_bounds]
        for bounds in [self.alpha_bounds, *gamma_bounds]:
            if bounds[0] >= bounds[1]:
                raise ValueError("Search bounds must satisfy 0 < low < high.")
        return self


class DistanceCacheConfig(ConfigModel):
    resident_cache_gib: float | None = Field(default=None, gt=0, allow_inf_nan=False,
        exclude_if=lambda v: v is None, description="Soft GPU distance budget in GiB. Offload validation geometries by reuse at G4 screening boundaries.")
    memory_options: list[Literal["active_set", "stream_validation", "tiled", "float32_storage",
                                 "fp64_prior", "fp64_retry", "fp64_finish"]] | None = Field(
        default=None, exclude_if=lambda v: v is None,
        description="Omitted or null selects active_set for packed G4. An explicit list replaces the default. Use [] to disable all strategies.")
    enabled: bool = True
    storage: Literal["device", "host", "device_packed"] = Field(
        default="device", exclude_if=lambda value: value == "device",
        description="For exact PyTorch CV, device_packed losslessly packs symmetric training blocks on the device. host keeps pairwise distances in CPU RAM and streams each block to the scoring device.",
    )
    block_size: PositiveInt = 2048
    dtype: Literal["float32", "float64"] | None = Field(default=None, description="null inherits execution.dtype.")
    n_jobs: StrictInt | None = -1
    memory_fraction: UnitFraction = 0.8

    @model_validator(mode="after")
    def valid_jobs(self):
        if self.n_jobs == 0:
            raise ValueError("n_jobs must be null or a non-zero integer.")
        return self


class TorchConfig(ConfigModel):
    device: Text | None = "auto"
    devices: Text | Annotated[list[Text], Field(min_length=1)] | None = None
    candidate_batch_size: PositiveInt = 1
    predict_batch_size: PositiveInt = 2048
    warmup_size: NonnegativeInt = Field(default=0, description="Optional deterministic matrix warm-up in this run's process, before the training timer; zero disables it.")


class ExecutionConfig(ConfigModel):
    backend: Literal["numpy", "pytorch"] = "numpy"
    dtype: Literal["float32", "float64"] = "float64"
    n_jobs: StrictInt | None = -1
    blas_threads: PositiveInt | None = 1
    prediction_batch_size: PositiveInt = Field(default=2048, description="Held-out rows loaded, preprocessed, and predicted per batch, on either backend.")
    distance_cache: DistanceCacheConfig = Field(default_factory=DistanceCacheConfig)
    torch: TorchConfig = Field(default_factory=TorchConfig)

    @model_validator(mode="after")
    def valid_jobs(self):
        if self.n_jobs == 0:
            raise ValueError("n_jobs must be null or a non-zero integer.")
        return self


class KernelAlignmentConfig(ConfigModel):
    enabled: bool = Field(default=False, description="Report centered alignment of the final fitted model's unweighted kernel terms using training/CV rows only.")
    max_samples: Annotated[StrictInt, Field(ge=3)] = Field(default=1000, description="Maximum uniformly sampled training/CV rows; sampled deterministically with the run seed. Kernel memory grows quadratically in this limit.")
    include_products: bool = Field(default=True, description="Include configured elementwise product terms after the base kernels, including terms with zero fitted weight.")
    include_target: bool = Field(default=False, description="Also report alignment with a linear target kernel for each target column on the same sampled training/CV rows. Requires enabled=true.")
    target_space: Literal["original", "transformed"] = Field(default="original", description="Target labels in original units or after the final fitted target transformer; independent of search.target_space. No baseline residual subtraction.")

    @model_validator(mode="after")
    def target_requires_alignment(self):
        if self.include_target and not self.enabled:
            raise ValueError("kernel_alignment.include_target requires kernel_alignment.enabled=true.")
        return self


class ReportingConfig(ConfigModel):
    render_plots: bool = Field(default=False, exclude_if=lambda v: not v,
        description="Render diagnostic PNGs at fit time. Numerical evidence is always retained.")
    save_model: bool = Field(default=False, exclude_if=lambda v: not v,
        description="Export the complete fitted estimator for trusted, same-environment inference.")
    memory_profile: bool = Field(default=False, exclude_if=lambda v: not v,
        description="Record G4 CUDA interval peaks and cache transfer bytes in runtime.cv_memory.")
    search_profile: bool = Field(default=False, exclude_if=lambda v: not v,
        description="Collect G4 phase timings and zero-weight work counters in search_summary.json.")
    screening_diagnostics: bool = Field(default=False, exclude_if=lambda v: not v,
        description="Trace G4 screening costs and final incumbent checks without requesting extra screens.")
    kernel_contributions: bool = False
    contribution_bayesian_trials: NonnegativeInt | None = None
    plot_max_samples: PositiveInt = Field(default=20000, description="Maximum held-out rows in diagnostic plots; full predictions and metrics are always saved.")
    kernel_alignment: KernelAlignmentConfig = Field(default_factory=KernelAlignmentConfig)


class OutputConfig(ConfigModel):
    directory: Text
    overwrite: bool = False


class RunConfig(ConfigModel):
    schema_version: Literal[1] = 1
    template_preset: TemplatePreset | None = Field(default=None, exclude_if=lambda v: v is None,
        description="Declared starting template. The resolved settings determine the actual search.")
    seed: Annotated[StrictInt, Field(ge=0, le=2**32 - 1)] | None = 1
    run_name: Text = "krr-run"
    verbosity: Annotated[StrictInt, Field(ge=0, le=2)] = 1
    descriptors: Annotated[list[DescriptorConfig], Field(min_length=1)]
    target: TargetConfig
    split: Annotated[RandomSplit | PredefinedSplitConfig, Field(discriminator="mode")]
    kernel_products: list[Annotated[list[Text], Field(min_length=2)]] = Field(default_factory=list)
    model: ModelConfig = Field(default_factory=ModelConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    reporting: ReportingConfig = Field(default_factory=ReportingConfig)
    output: OutputConfig

    def canonical_search(self):
        """Use the same search settings in resolved JSON, journals and metrics."""
        search = self.search.model_dump(mode="json")
        if self.model.mtl_mode == "shared_kernel":
            grid = SearchConfig.model_fields["task_couplings"].get_default(call_default_factory=True)
            if search["task_couplings"] == grid:
                search.pop("task_couplings")
        return search

    @field_validator("execution")
    @classmethod
    def default_g4_memory(cls, execution, info):
        # Resolve before freezing the JSON. Keep [] distinct from an omitted policy.
        search = info.data.get("search")
        cache = execution.distance_cache
        if (search and (search.paired_optimizer or "").startswith("g4")
                and cache.storage == "device_packed" and cache.memory_options is None):
            cache = cache.model_copy(update={"memory_options": ["active_set"]})
            return execution.model_copy(update={"distance_cache": cache})
        return execution

    @field_validator("schema_version", mode="before")
    @classmethod
    def integer_version(cls, value):
        if type(value) is not int:
            raise ValueError("schema_version must be integer 1.")
        return value

    @model_validator(mode="after")
    def consistent_run(self):
        contribution_trials=self.reporting.contribution_bayesian_trials
        if (self.reporting.kernel_contributions and contribution_trials is not None
                and 0 < contribution_trials < self.search.bayesian.rounds):
            raise ValueError("Contribution Bayesian trial cap must cover the configured number of rounds, or be zero.")
        g4 = (self.search.paired_optimizer or "").startswith("g4")
        options = self.execution.distance_cache.memory_options
        if self.execution.distance_cache.resident_cache_gib is not None:
            if (not g4 or self.execution.distance_cache.storage != "device_packed"
                    or options is not None and ("active_set" not in options or "stream_validation" in options)):
                raise ValueError("resident_cache_gib requires packed G4 with active_set and without stream_validation.")
        if options and (not g4 or self.execution.distance_cache.storage != "device_packed"
                        or len(set(options)) != len(options)):
            raise ValueError("Use distinct memory_options with G4 and device_packed storage.")
        precision = set(options or ()) & {"fp64_prior", "fp64_retry", "fp64_finish"}
        if precision and ("float32_storage" not in options or self.execution.dtype != "float64"
                          or self.execution.distance_cache.dtype == "float32"
                          or self.search.paired_optimizer != "g4h20"):
            raise ValueError("Compact precision options require float32_storage and float64 H20 computation.")
        if self.reporting.memory_profile and not g4:
            raise ValueError("reporting.memory_profile requires a G4 optimizer.")
        if self.reporting.search_profile and not g4:
            raise ValueError("reporting.search_profile requires a G4 optimizer.")
        if self.reporting.screening_diagnostics and not g4:
            raise ValueError("reporting.screening_diagnostics requires a G4 optimizer.")
        if g4 != (self.search.g4_budget is not None):
            raise ValueError("Specify search.g4_budget exactly for G4 searches.")
        if g4:
            budget = self.search.g4_budget
            if budget.screening_strategy and (
                    self.search.paired_optimizer != "g4h20" or budget.metric_strategy != "m4a"
                    or budget.expansion_strategy != "decoupled" or budget.admission_strategy
                    or budget.refinement_strategy):
                raise ValueError("Screening strategies require M4a H20 with decoupled Adam and default admission and refinement.")
            if budget.refinement_strategy:
                if (self.search.paired_optimizer != "g4h20" or budget.expansion_strategy != "decoupled"
                        or budget.admission_strategy):
                    raise ValueError("Refinement experiments require H20 with decoupled Adam and no admission override.")
                if budget.refinement_strategy == "r3" and (
                        budget.cycles < 3 or budget.cycle_evaluations < 4 or budget.cycle_evaluations % 2):
                    raise ValueError("R3 needs at least three cycles and an even cycle budget of at least four.")
            if budget.admission_strategy and self.search.paired_optimizer != "g4h20":
                raise ValueError("Curvature admission requires g4h20.")
            if budget.admission_strategy == "c1b" and budget.expansion_strategy == "directional":
                raise ValueError("Directional initialization requires zero-weight admissions.")
            if budget.expansion_strategy and (self.search.paired_optimizer != "g4h20" or budget.safeguard_expansion):
                raise ValueError("Expansion strategies require g4h20 with safeguard_expansion disabled.")
            if budget.safeguard_expansion and self.search.paired_optimizer != "g4h20":
                raise ValueError("Safeguarded expansion requires g4h20.")
            if budget.metric_strategy and self.search.paired_optimizer != "g4h20":
                raise ValueError("Metric strategies require g4h20.")
            if budget.wasserstein_channels and (budget.metric_strategy not in ("m3", "m4c") or
                    not set(budget.wasserstein_channels) <= {d.id for d in self.descriptors}):
                raise ValueError("Wasserstein channels require M3 or M4c and known descriptor IDs.")
            if budget.metric_strategy in ("m3", "m4a", "m4c") and any(
                    d.normalization != "standard" or d.pca_components is not None for d in self.descriptors):
                raise ValueError("Mahalanobis requires standard descriptor preprocessing without PCA.")
        if self.search.paired_optimizer in ("g4rescue", "g4h20") and self.search.g4_budget.alternative_restart:
            raise ValueError("H-rescue and H20 have their own duplicate policies. Disable alternative_restart.")
        if self.search.paired_optimizer:
            if (g4 or self.search.paired_optimizer == "g3") and len(self.descriptors) > 16:
                raise ValueError("G3/G4 support at most 16 initial descriptors.")
            cache = self.execution.distance_cache
            if (self.execution.backend != "pytorch" or self.execution.dtype != "float64"
                    or not cache.enabled or cache.storage == "host" or cache.dtype == "float32"
                    or self.model.backend != "exact" or self.model.linear_baseline or self.kernel_products
                    or self.search.kernel_family_cv or self.reporting.kernel_contributions
                    or self.search.scoring != "neg_mean_absolute_error" or self.search.target_space != "original"
                    or not isinstance(self.target.name, str)
                    or not (self.target.normalization == "standard"
                            or self.target.normalization == "log_standard" and self.target.readout is None
                            or self.target.normalization == "yeojohnson_bounded_standard"
                            and self.target.yeojohnson_bounds == [0., 2.])
                    or self.seed is None or any(d.kernel not in ("rbf", "laplacian") for d in self.descriptors)):
                raise ValueError("Paired search requires seeded single-target original MAE (standard, log-standard without readout, or bounded Yeo–Johnson), "
                                 "device-cached float64 Torch exact additive KRR starting from RBF/Laplacian.")
        schedule = self.search.family_schedule
        if schedule and (not self.search.kernel_family_cv or self.kernel_products):
            raise ValueError("Family schedules require kernel_family_cv=true and additive descriptor blocks.")
        if self.search.kernel_family_candidates is not None and not self.search.kernel_family_cv:
            raise ValueError("kernel_family_candidates requires kernel_family_cv=true.")
        if self.search.kernel_family_cv:
            if self.model.backend != "exact" or not self.execution.distance_cache.enabled:
                raise ValueError("Kernel-family CV requires cached exact KRR.")
            options = family_search_options([d.kernel for d in self.descriptors], self.search.kernel_family_candidates)
            remaining = self.search.bayesian.trials - 3 * len(self.descriptors) * (len(options) - 1)
            if schedule:
                b = self.search.bayesian
                r = self.search.random
                remaining = schedule.continuous_budget(len(self.descriptors), len(options),
                    (r.stage1, r.stage2, r.stage3), b.trials, b.rounds, b.timeout, b.patience)
            if remaining < self.search.bayesian.rounds:
                raise ValueError("Kernel-family CV must leave one trial per Bayesian round.")
        names = [descriptor.id for descriptor in self.descriptors]
        if len(set(names)) != len(names):
            raise ValueError("Descriptor ids must be unique.")
        if self.target.readout is not None:
            if self.target.readout.descriptor not in names:
                raise ValueError("target.readout.descriptor must name a descriptor ID.")
            if self.model.backend != "exact" or self.model.linear_baseline is not None:
                raise ValueError("target.readout requires exact KRR and model.linear_baseline=null.")
            if self.search.target_space != "original" or self.reporting.kernel_contributions:
                raise ValueError("target.readout requires original-unit scoring and disabled contribution ablations.")
            if self.reporting.kernel_alignment.target_space != "original":
                raise ValueError("target.readout target alignment currently requires original target units.")
        if self.model.linear_baseline is not None:
            if self.model.linear_baseline not in names:
                raise ValueError("model.linear_baseline must name a descriptor ID.")
            if self.model.backend != "exact":
                raise ValueError("model.linear_baseline currently requires exact KRR.")
            if self.reporting.kernel_contributions:
                raise ValueError("Kernel contribution ablations currently require model.linear_baseline=null.")
        seen = set()
        for factors in self.kernel_products:
            unknown = set(factors) - set(names)
            if unknown:
                raise ValueError(f"Unknown kernel product descriptor ids: {sorted(unknown)}")
            key = tuple(sorted(factors))
            if key in seen:
                raise ValueError(f"Duplicate kernel product: {factors}")
            seen.add(key)
        bounds = self.search.gamma_bounds
        if isinstance(bounds[0], list) and len(bounds) != len(names):
            raise ValueError("Per-descriptor gamma bounds must match the descriptor count.")
        if self.execution.distance_cache.storage != "device" and (
            self.execution.backend != "pytorch" or self.model.backend != "exact"
        ):
            raise ValueError("Non-default distance-cache storage requires exact PyTorch KRR.")
        if self.execution.backend == "pytorch" or self.model.backend == "nystrom":
            if any(d.kernel not in get_args(DistanceKernel) for d in self.descriptors):
                raise ValueError("PyTorch and Nystrom require a distance kernel (rbf or laplacian, matern32, matern52, rational_quadratic).")
        return self
