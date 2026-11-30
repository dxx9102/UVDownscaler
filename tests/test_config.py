from __future__ import annotations

from pathlib import Path

import pytest

from uvdownscaler.config import ProjectConfig, load_config, validate_config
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


def test_wind_direction_speed_threshold_validation(project_config: ProjectConfig) -> None:
    assert project_config.evaluation.wind_direction_min_speed == 0.5
    project_config.evaluation.wind_direction_min_speed = 0.0
    with pytest.raises(ConfigurationError, match="wind_direction_min_speed"):
        validate_config(project_config)
