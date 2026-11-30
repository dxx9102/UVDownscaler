from __future__ import annotations

from pathlib import Path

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


def test_wind_direction_speed_threshold_validation(project_config: ProjectConfig) -> None:
    assert project_config.evaluation.wind_direction_min_speed == 0.5
    project_config.evaluation.wind_direction_min_speed = 0.0
    with pytest.raises(ConfigurationError, match="wind_direction_min_speed"):
        validate_config(project_config)


def test_deterministic_physical_loss_defaults_and_loading(tmp_path: Path) -> None:
    default_config = ProjectConfig()
    assert isinstance(default_config.deterministic, DeterministicConfig)
    assert default_config.deterministic.direction_loss_weight == 0.0
    assert default_config.deterministic.speed_loss_weight == 0.0
    assert default_config.deterministic.direction_min_speed_mps == 0.5
    assert not hasattr(default_config.diffusion, "direction_loss_weight")

    yaml_path = tmp_path / "physical-loss.yaml"
    yaml_path.write_text(
        "data:\n  root: ${UVDOWNSCALER_DATA_ROOT}\n"
        "deterministic:\n"
        "  direction_loss_weight: 0.03\n"
        "  speed_loss_weight: 0.04\n"
        "  direction_min_speed_mps: 0.75\n",
        encoding="utf-8",
    )
    loaded = load_config(yaml_path, environ={"UVDOWNSCALER_DATA_ROOT": "/tmp/data"})
    assert loaded.deterministic.direction_loss_weight == 0.03
    assert loaded.deterministic.speed_loss_weight == 0.04
    assert loaded.deterministic.direction_min_speed_mps == 0.75

    overrides = _parse_overrides(
        [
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
    assert overridden.deterministic.direction_loss_weight == 0.05
    assert overridden.deterministic.speed_loss_weight == 0.1
    assert overridden.deterministic.direction_min_speed_mps == 0.8


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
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
