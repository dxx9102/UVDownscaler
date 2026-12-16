"""YAML-backed dataclass configuration with environment variable expansion."""

from __future__ import annotations

import dataclasses
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar, cast, get_origin, get_type_hints

import yaml

from uvdownscaler.errors import ConfigurationError

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_DEFAULT_VECTOR_LOSS_WEIGHT = 0.1
_T = TypeVar("_T")


@dataclass(slots=True)
class DataConfig:
    """NetCDF input contract and DataLoader settings."""

    root: str = "${UVDOWNSCALER_DATA_ROOT}"
    low_res_template: str = "uv10_{year}_clipped_LRes.nc"
    combined_low_res: str = "uv10_2019_2022_clipped_LRes.nc"
    high_res_template: str = "uv10_{year}_clipped_HR.nc"
    static_file: str = "fj_HR_new.nc"
    static_feature_set: str = "terrain-mask-coast-distance-v1"
    low_res_variables: tuple[str, str] = ("u10", "v10")
    high_res_variables: tuple[str, str] = ("u_10m", "v_10m")
    history_hours: int = 2
    batch_size: int = 8
    num_workers: int = 4
    pin_memory: bool = True
    persistent_workers: bool = True
    cache_low_res: bool = True
    cache_high_res: bool = True
    stats_chunk_times: int = 256
    statistics_file: str = "outputs/statistics/training_statistics.json"


@dataclass(slots=True)
class SplitConfig:
    """Target-time split by year; history may cross split boundaries."""

    train_years: tuple[int, ...] = (2019, 2020, 2021, 2022)
    val_years: tuple[int, ...] = (2023,)
    test_years: tuple[int, ...] = (2024,)


@dataclass(slots=True)
class ModelConfig:
    """Shared U-Net architecture settings."""

    base_channels: int = 32
    depth: int = 4
    dropout: float = 0.0
    time_embedding_dim: int = 8
    deterministic_head_mode: str = "residual"

    def __getattr__(self, name: str) -> Any:
        if name == "deterministic_head_mode":
            return "residual"
        raise AttributeError(f"{type(self).__name__} object has no attribute {name!r}")


@dataclass(slots=True)
class TrainingStageConfig:
    """Optimization settings shared by the two training stages."""

    learning_rate: float = 1.0e-4
    weight_decay: float = 1.0e-5
    max_epochs: int = 100
    gradient_loss_weight: float = 0.1
    early_stopping_patience: int = 12


@dataclass(slots=True)
class DeterministicConfig(TrainingStageConfig):
    """Stage-one optimization and optional physical wind losses."""

    vector_loss_weight: float = _DEFAULT_VECTOR_LOSS_WEIGHT
    direction_loss_weight: float = 0.0
    speed_loss_weight: float = 0.0
    direction_min_speed_mps: float = 0.5
    residual_orthogonality_weight: float = 0.01
    scale_identity_weight: float = 0.001
    sea_high_wind_speed_loss_weight: float = 0.05
    sea_high_wind_start_mps: float = 8.0
    sea_high_wind_full_weight_mps: float = 12.0

    def __getattr__(self, name: str) -> Any:
        """Read the vector-loss default from pre-field Lightning checkpoints."""

        if name == "vector_loss_weight":
            return _DEFAULT_VECTOR_LOSS_WEIGHT
        if name == "residual_orthogonality_weight":
            return 0.0
        if name == "scale_identity_weight":
            return 0.0
        if name == "sea_high_wind_speed_loss_weight":
            return 0.0
        if name == "sea_high_wind_start_mps":
            return 8.0
        if name == "sea_high_wind_full_weight_mps":
            return 12.0
        raise AttributeError(f"{type(self).__name__} object has no attribute {name!r}")


@dataclass(slots=True)
class DiffusionConfig(TrainingStageConfig):
    """EDM noise schedule and ensemble inference settings."""

    train_batch_size: int = 1
    inference_batch_size: int = 1
    member_chunk_size: int = 1
    sigma_min: float = 0.002
    sigma_max: float = 80.0
    rho: float = 7.0
    p_mean: float = -1.2
    p_std: float = 1.2
    sampler_steps: int = 18
    ensemble_members: int = 16
    seed: int = 20261130
    residual_statistics_dir: str = "outputs/statistics/diffusion/residual"
    head_mode: str = "shared"

    def __getattr__(self, name: str) -> Any:
        if name == "head_mode":
            return "shared"
        raise AttributeError(f"{type(self).__name__} object has no attribute {name!r}")


@dataclass(slots=True)
class ExperimentConfig:
    """Trainer and output path settings."""

    accelerator: str = "gpu"
    devices: int | tuple[int, ...] | str = 1
    precision: str = "16-mixed"
    log_dir: str = "outputs/logs"
    checkpoint_dir: str = "outputs/checkpoints"
    deterministic_checkpoint: str = "outputs/checkpoints/deterministic.ckpt"
    diffusion_checkpoint: str = "outputs/checkpoints/diffusion.ckpt"
    resume: str | None = None
    seed: int = 20261130
    log_every_n_steps: int = 50
    progress_bar_refresh_rate: int = 50


@dataclass(slots=True)
class OutputConfig:
    """Prediction output defaults."""

    directory: str = "outputs/predictions"
    save_members: bool = False


@dataclass(slots=True)
class EvaluationConfig:
    """Metric definitions shared by land, sea, and combined evaluation."""

    wind_direction_min_speed: float = 0.5


@dataclass(slots=True)
class ProjectConfig:
    """Complete project configuration."""

    data: DataConfig = field(default_factory=DataConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    deterministic: DeterministicConfig = field(default_factory=DeterministicConfig)
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)
    training: ExperimentConfig = field(default_factory=ExperimentConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON/YAML-serializable configuration dictionary."""

        return _dataclass_to_dict(self)


def _expand_string(value: str, environ: dict[str, str]) -> str:
    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in environ:
            raise ConfigurationError(
                f"Environment variable {name} is required by configuration but is not set."
            )
        return environ[name]

    return _ENV_PATTERN.sub(replace, value)


def _expand_env(value: Any, environ: dict[str, str]) -> Any:
    if isinstance(value, str):
        return _expand_string(value, environ)
    if isinstance(value, list):
        return [_expand_env(item, environ) for item in value]
    if isinstance(value, dict):
        return {key: _expand_env(item, environ) for key, item in value.items()}
    return value


def _construct_dataclass(cls: type[_T], values: dict[str, Any], prefix: str) -> _T:
    if not isinstance(values, dict):
        raise ConfigurationError(f"Configuration section {prefix or '<root>'} must be a mapping.")
    fields = {item.name: item for item in dataclasses.fields(cast(Any, cls))}
    type_hints = get_type_hints(cls)
    unknown = sorted(set(values) - set(fields))
    if unknown:
        raise ConfigurationError(f"Unknown keys in {prefix or '<root>'}: {', '.join(unknown)}")
    converted: dict[str, Any] = {}
    for name, item in values.items():
        field_type = type_hints.get(name, fields[name].type)
        if dataclasses.is_dataclass(field_type):
            converted[name] = _construct_dataclass(
                cast(type[Any], field_type),
                item,
                f"{prefix}.{name}".strip("."),
            )
            continue
        if get_origin(field_type) is tuple and isinstance(item, list):
            converted[name] = tuple(item)
        else:
            converted[name] = item
    return cls(**converted)


def load_config(
    path: str | Path | None = None,
    *,
    environ: dict[str, str] | None = None,
    overrides: dict[str, Any] | None = None,
) -> ProjectConfig:
    """Load a YAML configuration, expand environment variables, and validate keys."""

    raw: dict[str, Any] = {}
    if path is not None:
        config_path = Path(path)
        if not config_path.is_file():
            raise ConfigurationError(f"Configuration file does not exist: {config_path}")
        try:
            loaded = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            raise ConfigurationError(f"Invalid YAML in {config_path}: {exc}") from exc
        if not isinstance(loaded, dict):
            raise ConfigurationError(f"Configuration root in {config_path} must be a mapping.")
        raw = loaded

    for dotted_key, value in (overrides or {}).items():
        section, separator, name = dotted_key.partition(".")
        if not separator:
            raise ConfigurationError(f"Override must use section.key form: {dotted_key}")
        section_values = raw.setdefault(section, {})
        if not isinstance(section_values, dict):
            raise ConfigurationError(f"Cannot override non-mapping section {section}.")
        section_values[name] = value

    expanded = _expand_env(raw, dict(os.environ if environ is None else environ))
    config = _construct_dataclass(ProjectConfig, expanded, "")
    config.data.root = _expand_string(
        config.data.root, dict(os.environ if environ is None else environ)
    )
    validate_config(config)
    return config


def validate_config(config: ProjectConfig) -> None:
    """Validate values that would otherwise fail deep inside training."""

    if not config.data.root:
        raise ConfigurationError("data.root must be set through UVDOWNSCALER_DATA_ROOT.")
    if config.data.history_hours != 2:
        raise ConfigurationError(
            "data.history_hours must be 2 for the fixed three-time input contract."
        )
    if not config.data.statistics_file:
        raise ConfigurationError("data.statistics_file must not be empty.")
    if (
        isinstance(config.data.stats_chunk_times, bool)
        or not isinstance(config.data.stats_chunk_times, int)
        or config.data.stats_chunk_times <= 0
    ):
        raise ConfigurationError("data.stats_chunk_times must be a positive integer.")
    if config.data.batch_size < 1:
        raise ConfigurationError("data.batch_size must be positive.")
    if not isinstance(config.data.cache_low_res, bool):
        raise ConfigurationError("data.cache_low_res must be a boolean.")
    if not isinstance(config.data.cache_high_res, bool):
        raise ConfigurationError("data.cache_high_res must be a boolean.")
    for name in ("log_every_n_steps", "progress_bar_refresh_rate"):
        value = getattr(config.training, name)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ConfigurationError(f"training.{name} must be a positive integer.")
    if config.data.static_feature_set not in {
        "terrain-mask-v1",
        "terrain-mask-coast-distance-v1",
    }:
        raise ConfigurationError(
            "data.static_feature_set must be 'terrain-mask-v1' or 'terrain-mask-coast-distance-v1'."
        )
    for stage_name in ("deterministic", "diffusion"):
        weight_decay = getattr(config, stage_name).weight_decay
        if (
            isinstance(weight_decay, bool)
            or not isinstance(weight_decay, (int, float))
            or not math.isfinite(weight_decay)
            or weight_decay < 0
        ):
            raise ConfigurationError(f"{stage_name}.weight_decay must be finite and non-negative.")
    vector_loss_weight = config.deterministic.vector_loss_weight
    if (
        isinstance(vector_loss_weight, bool)
        or not isinstance(vector_loss_weight, (int, float))
        or not math.isfinite(vector_loss_weight)
        or vector_loss_weight < 0
    ):
        raise ConfigurationError(
            "deterministic.vector_loss_weight must be finite and non-negative."
        )
    if not isinstance(
        config.model.deterministic_head_mode, str
    ) or config.model.deterministic_head_mode not in {
        "residual",
        "scale_residual",
        "sea_scale_residual",
    }:
        raise ConfigurationError(
            "model.deterministic_head_mode must be residual, scale_residual, or sea_scale_residual."
        )
    for name in ("residual_orthogonality_weight", "scale_identity_weight"):
        value = getattr(config.deterministic, name)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise ConfigurationError(f"deterministic.{name} must be finite and non-negative.")
    for name in (
        "sea_high_wind_speed_loss_weight",
        "sea_high_wind_start_mps",
        "sea_high_wind_full_weight_mps",
    ):
        value = getattr(config.deterministic, name)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise ConfigurationError(f"deterministic.{name} must be finite and non-negative.")
    if (
        config.deterministic.sea_high_wind_full_weight_mps
        <= config.deterministic.sea_high_wind_start_mps
    ):
        raise ConfigurationError(
            "deterministic.sea_high_wind_full_weight_mps must be greater than sea_high_wind_start_mps."
        )
    if (
        not math.isfinite(config.deterministic.direction_loss_weight)
        or config.deterministic.direction_loss_weight < 0
    ):
        raise ConfigurationError(
            "deterministic.direction_loss_weight must be finite and non-negative."
        )
    if (
        not math.isfinite(config.deterministic.speed_loss_weight)
        or config.deterministic.speed_loss_weight < 0
    ):
        raise ConfigurationError("deterministic.speed_loss_weight must be finite and non-negative.")
    if (
        not math.isfinite(config.deterministic.direction_min_speed_mps)
        or config.deterministic.direction_min_speed_mps <= 0
    ):
        raise ConfigurationError(
            "deterministic.direction_min_speed_mps must be finite and positive."
        )
    if config.diffusion.train_batch_size < 1:
        raise ConfigurationError("diffusion.train_batch_size must be positive.")
    if not isinstance(config.diffusion.head_mode, str) or config.diffusion.head_mode not in (
        "shared",
        "land_sea",
    ):
        raise ConfigurationError("diffusion.head_mode must be 'shared' or 'land_sea'.")
    if config.diffusion.inference_batch_size < 1:
        raise ConfigurationError("diffusion.inference_batch_size must be positive.")
    if config.diffusion.member_chunk_size < 1:
        raise ConfigurationError("diffusion.member_chunk_size must be positive.")
    if (
        not isinstance(config.diffusion.residual_statistics_dir, str)
        or not config.diffusion.residual_statistics_dir.strip()
    ):
        raise ConfigurationError("diffusion.residual_statistics_dir must be a non-empty path.")
    if (
        not math.isfinite(config.evaluation.wind_direction_min_speed)
        or config.evaluation.wind_direction_min_speed <= 0
    ):
        raise ConfigurationError("evaluation.wind_direction_min_speed must be positive.")
    if config.data.num_workers < 0:
        raise ConfigurationError("data.num_workers cannot be negative.")
    if config.model.base_channels < 4 or config.model.depth < 1:
        raise ConfigurationError("model.base_channels must be >= 4 and depth >= 1.")
    if not isinstance(config.model.time_embedding_dim, int) or config.model.time_embedding_dim < 1:
        raise ConfigurationError("model.time_embedding_dim must be positive.")
    if config.training.precision == "16-mixed" and config.training.accelerator == "cpu":
        raise ConfigurationError("16-mixed precision requires a GPU accelerator.")
    if config.diffusion.sigma_min <= 0 or config.diffusion.sigma_max <= 0:
        raise ConfigurationError("EDM sigma values must be positive.")
    if config.diffusion.sigma_min >= config.diffusion.sigma_max:
        raise ConfigurationError("diffusion.sigma_min must be smaller than sigma_max.")
    if config.diffusion.rho <= 0 or config.diffusion.sampler_steps < 2:
        raise ConfigurationError("diffusion.rho must be positive and sampler_steps >= 2.")
    if config.diffusion.ensemble_members < 2:
        raise ConfigurationError("diffusion.ensemble_members must be at least 2.")
    train_years = set(config.split.train_years)
    val_years = set(config.split.val_years)
    test_years = set(config.split.test_years)
    if train_years & val_years or train_years & test_years or val_years & test_years:
        raise ConfigurationError("Train, validation, and test target years must be disjoint.")


def _dataclass_to_dict(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return {
            item.name: _dataclass_to_dict(getattr(value, item.name))
            for item in dataclasses.fields(value)
        }
    if isinstance(value, tuple):
        return list(value)
    return value
