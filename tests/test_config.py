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
    assert project_config.diffusion.train_batch_size == 1
    assert project_config.diffusion.inference_batch_size == 1
    assert project_config.diffusion.member_chunk_size == 1

    project_config.diffusion.inference_batch_size = 0
    with pytest.raises(ConfigurationError, match="inference_batch_size"):
        validate_config(project_config)


def test_time_embedding_dimension_default_and_validation(project_config: ProjectConfig) -> None:
    assert project_config.model.time_embedding_dim == 8
    project_config.model.time_embedding_dim = 0
    with pytest.raises(ConfigurationError, match="time_embedding_dim"):
        validate_config(project_config)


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
    assert not hasattr(default_config.diffusion, "direction_loss_weight")

    yaml_path = tmp_path / "physical-loss.yaml"
    yaml_path.write_text(
        "data:\n  root: ${UVDOWNSCALER_DATA_ROOT}\n"
        "deterministic:\n"
        "  vector_loss_weight: 0.02\n"
        "  direction_loss_weight: 0.03\n"
        "  speed_loss_weight: 0.04\n"
        "  direction_min_speed_mps: 0.75\n",
        encoding="utf-8",
    )
    loaded = load_config(yaml_path, environ={"UVDOWNSCALER_DATA_ROOT": "/tmp/data"})
    assert loaded.deterministic.vector_loss_weight == 0.02
    assert loaded.deterministic.direction_loss_weight == 0.03
    assert loaded.deterministic.speed_loss_weight == 0.04
    assert loaded.deterministic.direction_min_speed_mps == 0.75

    overrides = _parse_overrides(
        [
            "deterministic.vector_loss_weight=0.06",
            "deterministic.direction_loss_weight=0.05",
            "deterministic.speed_loss_weight=0.1",
            "deterministic.direction_min_speed_mps=0.8",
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


def test_deterministic_config_reads_legacy_missing_vector_loss_weight() -> None:
    legacy_config = DeterministicConfig()
    del legacy_config.vector_loss_weight

    assert legacy_config.vector_loss_weight == 0.1
    legacy_config_with_missing_field = cast(Any, legacy_config)
    with pytest.raises(AttributeError, match="missing_field"):
        _ = legacy_config_with_missing_field.missing_field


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
    ],
)
def test_deterministic_physical_loss_validation(
    project_config: ProjectConfig, field: str, value: float, match: str
) -> None:
    setattr(project_config.deterministic, field, value)
    with pytest.raises(ConfigurationError, match=match):
        validate_config(project_config)
