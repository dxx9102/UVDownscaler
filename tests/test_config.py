from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest

from uvdownscaler.cli import _parse_overrides
from uvdownscaler.config import (
    DeterministicConfig,
    ProjectConfig,
    load_config,
    validate_config,
)
from uvdownscaler.errors import ConfigurationError

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def test_parse_overrides_handles_scientific_notation_without_broad_casting() -> None:
    parsed = _parse_overrides(
        [
            "scientific.a=1e-4",
            "scientific.b=5e-5",
            "scientific.c=1E-4",
            "scientific.d=.5e-3",
            "ordinary.auto=auto",
            "ordinary.short_exponent=1e",
            "ordinary.missing_mantissa=e-4",
            "ordinary.text=abc",
            "ordinary.boolean=true",
            "ordinary.integer=1",
            "ordinary.float=1.0",
        ]
    )

    assert parsed["scientific.a"] == pytest.approx(1e-4)
    assert parsed["scientific.b"] == pytest.approx(5e-5)
    assert parsed["scientific.c"] == pytest.approx(1e-4)
    assert parsed["scientific.d"] == pytest.approx(5e-4)
    assert all(isinstance(parsed[f"scientific.{name}"], float) for name in ("a", "b", "c", "d"))
    assert parsed["ordinary.auto"] == "auto"
    assert parsed["ordinary.short_exponent"] == "1e"
    assert parsed["ordinary.missing_mantissa"] == "e-4"
    assert parsed["ordinary.text"] == "abc"
    assert parsed["ordinary.boolean"] is True
    assert parsed["ordinary.integer"] == 1
    assert type(parsed["ordinary.integer"]) is int
    assert parsed["ordinary.float"] == 1.0


def test_load_config_applies_scientific_weight_decay_to_one_stage_only() -> None:
    deterministic = load_config(
        DEFAULT_CONFIG_PATH,
        environ={"UVDOWNSCALER_DATA_ROOT": "/tmp/data"},
        overrides=_parse_overrides(["deterministic.weight_decay=1e-4"]),
    )
    assert deterministic.deterministic.weight_decay == pytest.approx(1e-4)
    assert deterministic.diffusion.weight_decay == pytest.approx(1e-5)

    diffusion = load_config(
        DEFAULT_CONFIG_PATH,
        environ={"UVDOWNSCALER_DATA_ROOT": "/tmp/data"},
        overrides=_parse_overrides(["diffusion.weight_decay=2e-4"]),
    )
    assert diffusion.deterministic.weight_decay == pytest.approx(1e-5)
    assert diffusion.diffusion.weight_decay == pytest.approx(2e-4)


@pytest.mark.parametrize("stage_name", ["deterministic", "diffusion"])
@pytest.mark.parametrize(
    "invalid_weight_decay",
    ["1e-4", True, float("nan"), float("inf"), -1e-4],
)
def test_weight_decay_validation_rejects_invalid_values(
    project_config: ProjectConfig, stage_name: str, invalid_weight_decay: object
) -> None:
    stage = getattr(project_config, stage_name)
    stage.weight_decay = invalid_weight_decay

    with pytest.raises(ConfigurationError, match=rf"{stage_name}\.weight_decay"):
        validate_config(project_config)


@pytest.mark.parametrize("stage_name", ["deterministic", "diffusion"])
def test_weight_decay_validation_accepts_zero(
    project_config: ProjectConfig, stage_name: str
) -> None:
    getattr(project_config, stage_name).weight_decay = 0.0

    validate_config(project_config)


def test_config_expands_data_root_and_rejects_overlapping_splits(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "data:\n  root: ${UVDOWNSCALER_DATA_ROOT}\nsplit:\n  train_years: [2022]\n  val_years: [2022]\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="disjoint"):
        load_config(config_path, environ={"UVDOWNSCALER_DATA_ROOT": "/tmp/data"})


def test_missing_environment_variable_is_readable(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("data:\n  root: ${MISSING_UVD_ROOT}\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="MISSING_UVD_ROOT"):
        load_config(config_path, environ={})


def test_diffusion_batch_defaults_and_validation(project_config: ProjectConfig) -> None:
    assert project_config.diffusion.head_mode == "shared"
    assert project_config.diffusion.train_batch_size == 1
    assert project_config.diffusion.inference_batch_size == 1
    assert project_config.diffusion.member_chunk_size == 1
    assert (
        project_config.diffusion.residual_statistics_dir == "outputs/statistics/diffusion/residual"
    )

    project_config.diffusion.inference_batch_size = 0
    with pytest.raises(ConfigurationError, match="inference_batch_size"):
        validate_config(project_config)


def test_diffusion_head_mode_validation(project_config: ProjectConfig) -> None:
    project_config.diffusion.head_mode = "land_sea"
    validate_config(project_config)
    project_config.diffusion.head_mode = "unknown"
    with pytest.raises(ConfigurationError, match=r"diffusion\.head_mode"):
        validate_config(project_config)


def test_legacy_diffusion_config_defaults_new_head_mode() -> None:
    diffusion = ProjectConfig().diffusion
    delattr(diffusion, "head_mode")
    assert diffusion.head_mode == "shared"


def test_time_embedding_dimension_default_and_validation(project_config: ProjectConfig) -> None:
    assert project_config.model.time_embedding_dim == 8
    project_config.model.time_embedding_dim = 0
    with pytest.raises(ConfigurationError, match="time_embedding_dim"):
        validate_config(project_config)


@pytest.mark.parametrize("field", ["residual_orthogonality_weight", "scale_identity_weight"])
@pytest.mark.parametrize("invalid", [True, "0.1", None, float("nan"), float("inf"), -1.0])
def test_scale_regularizer_weights_require_finite_nonnegative_numbers(
    project_config: ProjectConfig, field: str, invalid: object
) -> None:
    setattr(project_config.deterministic, field, invalid)
    with pytest.raises(ConfigurationError, match=rf"deterministic\.{field}"):
        validate_config(project_config)


def test_deterministic_head_mode_validation(project_config: ProjectConfig) -> None:
    project_config.model.deterministic_head_mode = "sea_scale_residual"
    validate_config(project_config)
    project_config.model.deterministic_head_mode = "unknown"
    with pytest.raises(ConfigurationError, match="deterministic_head_mode"):
        validate_config(project_config)


def test_legacy_slots_objects_supply_new_scale_defaults() -> None:
    model = ProjectConfig().model
    deterministic = DeterministicConfig()
    delattr(model, "deterministic_head_mode")
    delattr(deterministic, "residual_orthogonality_weight")
    delattr(deterministic, "scale_identity_weight")
    assert model.deterministic_head_mode == "residual"
    assert deterministic.residual_orthogonality_weight == 0.0
    assert deterministic.scale_identity_weight == 0.0


def test_statistics_configuration_validation(project_config: ProjectConfig) -> None:
    project_config.data.stats_chunk_times = 0
    with pytest.raises(ConfigurationError, match="stats_chunk_times"):
        validate_config(project_config)
    project_config.data.stats_chunk_times = 1
    project_config.data.statistics_file = ""
    with pytest.raises(ConfigurationError, match="statistics_file"):
        validate_config(project_config)


def test_low_res_cache_default_and_boolean_validation(project_config: ProjectConfig) -> None:
    assert project_config.data.cache_low_res is True
    data_config = cast(Any, project_config.data)
    for invalid_value in (0, 1, "true", None):
        data_config.cache_low_res = invalid_value
        with pytest.raises(ConfigurationError, match=r"cache_low_res.*boolean"):
            validate_config(project_config)


def test_high_res_cache_default_and_boolean_validation(project_config: ProjectConfig) -> None:
    assert project_config.data.cache_high_res is True
    data_config = cast(Any, project_config.data)
    for invalid_value in (0, 1, "true", None):
        data_config.cache_high_res = invalid_value
        with pytest.raises(ConfigurationError, match=r"cache_high_res.*boolean"):
            validate_config(project_config)


@pytest.mark.parametrize("field", ["log_every_n_steps", "progress_bar_refresh_rate"])
@pytest.mark.parametrize("invalid_value", [True, False, 0, -1, 1.5, "50", None])
def test_training_logging_intervals_require_positive_integers(
    project_config: ProjectConfig, field: str, invalid_value: object
) -> None:
    setattr(project_config.training, field, invalid_value)
    with pytest.raises(ConfigurationError, match=rf"training\.{field}.*positive integer"):
        validate_config(project_config)


def test_training_logging_interval_defaults() -> None:
    config = ProjectConfig()
    assert config.training.log_every_n_steps == 50
    assert config.training.progress_bar_refresh_rate == 50


def test_wind_direction_speed_threshold_validation(project_config: ProjectConfig) -> None:
    assert project_config.evaluation.wind_direction_min_speed == 0.5
    project_config.evaluation.wind_direction_min_speed = 0.0
    with pytest.raises(ConfigurationError, match="wind_direction_min_speed"):
        validate_config(project_config)


def test_deterministic_physical_loss_defaults_and_loading(tmp_path: Path) -> None:
    default_config = ProjectConfig()
    assert isinstance(default_config.deterministic, DeterministicConfig)
    assert default_config.deterministic.vector_loss_weight == 0.1
    assert default_config.deterministic.direction_loss_weight == 0.0
    assert default_config.deterministic.speed_loss_weight == 0.0
    assert default_config.deterministic.direction_min_speed_mps == 0.5
    assert default_config.deterministic.sea_high_wind_speed_loss_weight == 0.05
    assert default_config.deterministic.sea_high_wind_start_mps == 8.0
    assert default_config.deterministic.sea_high_wind_full_weight_mps == 12.0
    assert not hasattr(default_config.diffusion, "direction_loss_weight")

    yaml_path = tmp_path / "physical-loss.yaml"
    yaml_path.write_text(
        "data:\n  root: ${UVDOWNSCALER_DATA_ROOT}\n"
        "deterministic:\n"
        "  vector_loss_weight: 0.02\n"
        "  direction_loss_weight: 0.03\n"
        "  speed_loss_weight: 0.04\n"
        "  direction_min_speed_mps: 0.75\n"
        "  sea_high_wind_speed_loss_weight: 0.06\n"
        "  sea_high_wind_start_mps: 7.5\n"
        "  sea_high_wind_full_weight_mps: 13.0\n",
        encoding="utf-8",
    )
    loaded = load_config(yaml_path, environ={"UVDOWNSCALER_DATA_ROOT": "/tmp/data"})
    assert loaded.deterministic.vector_loss_weight == 0.02
    assert loaded.deterministic.direction_loss_weight == 0.03
    assert loaded.deterministic.speed_loss_weight == 0.04
    assert loaded.deterministic.direction_min_speed_mps == 0.75
    assert loaded.deterministic.sea_high_wind_speed_loss_weight == 0.06
    assert loaded.deterministic.sea_high_wind_start_mps == 7.5
    assert loaded.deterministic.sea_high_wind_full_weight_mps == 13.0

    overrides = _parse_overrides(
        [
            "deterministic.vector_loss_weight=0.06",
            "deterministic.direction_loss_weight=0.05",
            "deterministic.speed_loss_weight=0.1",
            "deterministic.direction_min_speed_mps=0.8",
            "deterministic.sea_high_wind_speed_loss_weight=0.07",
            "deterministic.sea_high_wind_start_mps=7.0",
            "deterministic.sea_high_wind_full_weight_mps=14.0",
        ]
    )
    overridden = load_config(
        yaml_path,
        environ={"UVDOWNSCALER_DATA_ROOT": "/tmp/data"},
        overrides=overrides,
    )
    assert overridden.deterministic.vector_loss_weight == 0.06
    assert overridden.deterministic.direction_loss_weight == 0.05
    assert overridden.deterministic.speed_loss_weight == 0.1
    assert overridden.deterministic.direction_min_speed_mps == 0.8
    assert overridden.deterministic.sea_high_wind_speed_loss_weight == 0.07
    assert overridden.deterministic.sea_high_wind_start_mps == 7.0
    assert overridden.deterministic.sea_high_wind_full_weight_mps == 14.0


def test_deterministic_config_reads_legacy_missing_vector_loss_weight() -> None:
    legacy_config = DeterministicConfig()
    del legacy_config.vector_loss_weight

    assert legacy_config.vector_loss_weight == 0.1
    legacy_config_with_missing_field = cast(Any, legacy_config)
    with pytest.raises(AttributeError, match="missing_field"):
        _ = legacy_config_with_missing_field.missing_field


def test_deterministic_config_reads_legacy_missing_high_wind_fields() -> None:
    legacy_config = DeterministicConfig()
    del legacy_config.sea_high_wind_speed_loss_weight
    del legacy_config.sea_high_wind_start_mps
    del legacy_config.sea_high_wind_full_weight_mps
    assert legacy_config.sea_high_wind_speed_loss_weight == 0.0
    assert legacy_config.sea_high_wind_start_mps == 8.0
    assert legacy_config.sea_high_wind_full_weight_mps == 12.0


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("vector_loss_weight", -0.1, "vector_loss_weight"),
        ("vector_loss_weight", float("inf"), "vector_loss_weight"),
        ("vector_loss_weight", float("nan"), "vector_loss_weight"),
        ("vector_loss_weight", "0.1", "vector_loss_weight"),
        ("vector_loss_weight", True, "vector_loss_weight"),
        ("direction_loss_weight", -0.1, "direction_loss_weight"),
        ("direction_loss_weight", float("inf"), "direction_loss_weight"),
        ("speed_loss_weight", -0.1, "speed_loss_weight"),
        ("speed_loss_weight", float("nan"), "speed_loss_weight"),
        ("direction_min_speed_mps", 0.0, "direction_min_speed_mps"),
        ("direction_min_speed_mps", -0.5, "direction_min_speed_mps"),
        ("direction_min_speed_mps", float("inf"), "direction_min_speed_mps"),
        ("sea_high_wind_speed_loss_weight", -0.1, "sea_high_wind_speed_loss_weight"),
        ("sea_high_wind_speed_loss_weight", True, "sea_high_wind_speed_loss_weight"),
        ("sea_high_wind_speed_loss_weight", "0.1", "sea_high_wind_speed_loss_weight"),
        ("sea_high_wind_speed_loss_weight", float("inf"), "sea_high_wind_speed_loss_weight"),
        ("sea_high_wind_speed_loss_weight", float("nan"), "sea_high_wind_speed_loss_weight"),
        ("sea_high_wind_start_mps", float("nan"), "sea_high_wind_start_mps"),
        ("sea_high_wind_start_mps", "8", "sea_high_wind_start_mps"),
        ("sea_high_wind_start_mps", True, "sea_high_wind_start_mps"),
        ("sea_high_wind_start_mps", float("inf"), "sea_high_wind_start_mps"),
        ("sea_high_wind_start_mps", -1.0, "sea_high_wind_start_mps"),
        ("sea_high_wind_full_weight_mps", "12", "sea_high_wind_full_weight_mps"),
        ("sea_high_wind_full_weight_mps", True, "sea_high_wind_full_weight_mps"),
        ("sea_high_wind_full_weight_mps", float("inf"), "sea_high_wind_full_weight_mps"),
        ("sea_high_wind_full_weight_mps", float("nan"), "sea_high_wind_full_weight_mps"),
        ("sea_high_wind_full_weight_mps", -1.0, "sea_high_wind_full_weight_mps"),
        ("sea_high_wind_full_weight_mps", 7.0, "sea_high_wind_full_weight_mps"),
    ],
)
def test_deterministic_physical_loss_validation(
    project_config: ProjectConfig, field: str, value: float, match: str
) -> None:
    setattr(project_config.deterministic, field, value)
    with pytest.raises(ConfigurationError, match=match):
        validate_config(project_config)
