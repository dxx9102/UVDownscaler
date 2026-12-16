"""Versioned, self-describing checkpoint bundles."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import torch

from uvdownscaler.config import ModelConfig, ProjectConfig
from uvdownscaler.data import (
    NORMALIZATION_VERSION,
    TIME_FEATURE_ORDER,
    TIME_FEATURE_VERSION,
    ResidualStatistics,
    TrainingStatistics,
    data_contract,
)
from uvdownscaler.errors import CheckpointCompatibilityError
from uvdownscaler.models.deterministic import DeterministicUNet
from uvdownscaler.models.diffusion import EDMPrecond
from uvdownscaler.portable_paths import artifact_path

BUNDLE_SCHEMA_VERSION = 3
Stage = Literal["deterministic", "diffusion"]


def save_checkpoint_bundle(
    path: str | Path,
    *,
    stage: Stage,
    model: torch.nn.Module,
    config: ProjectConfig,
    statistics: TrainingStatistics,
    latitude: Any,
    longitude: Any,
    residual_statistics: ResidualStatistics | None = None,
    deterministic_model: torch.nn.Module | None = None,
) -> Path:
    """Save a portable bundle without embedding the machine-specific data root."""

    if stage not in {"deterministic", "diffusion"}:
        raise ValueError(f"Unknown checkpoint stage: {stage}")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    serialized_config = config.to_dict()
    serialized_config["data"]["root"] = "${UVDOWNSCALER_DATA_ROOT}"
    training_config = serialized_config.get("training", {})
    for key in (
        "log_dir",
        "checkpoint_dir",
        "deterministic_checkpoint",
        "diffusion_checkpoint",
        "resume",
    ):
        value = training_config.get(key)
        if isinstance(value, str) and Path(value).is_absolute():
            training_config[key] = artifact_path(value)
    architecture_model = model
    if not isinstance(architecture_model, (DeterministicUNet, EDMPrecond)):
        raise CheckpointCompatibilityError("Cannot identify checkpoint architecture model.")
    model_config = {
        "base_channels": getattr(architecture_model, "base_channels", config.model.base_channels),
        "depth": getattr(architecture_model, "depth", config.model.depth),
        "dropout": getattr(architecture_model, "dropout", config.model.dropout),
        "time_embedding_dim": getattr(
            architecture_model, "time_embedding_dim", config.model.time_embedding_dim
        ),
        "deterministic_head_mode": config.model.deterministic_head_mode,
    }
    if stage == "deterministic" and isinstance(model, DeterministicUNet):
        model_config["deterministic_head_mode"] = model.deterministic_head_mode
    payload: dict[str, Any] = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "stage": stage,
        "model_state_dict": model.state_dict(),
        "model_config": model_config,
        "config": serialized_config,
        "training_statistics": statistics.to_dict(),
        "data_contract": data_contract(config),
        "grid": {
            "latitude": torch.as_tensor(latitude, dtype=torch.float64).clone(),
            "longitude": torch.as_tensor(longitude, dtype=torch.float64).clone(),
            "shape": [len(latitude), len(longitude)],
            "time": "target time t; inputs at t-2h, t-1h, t",
        },
        "residual_statistics": (
            residual_statistics.to_dict() if residual_statistics is not None else None
        ),
        "deterministic_model_state_dict": (
            deterministic_model.state_dict() if deterministic_model is not None else None
        ),
    }
    if stage == "diffusion" and isinstance(model, EDMPrecond):
        payload["diffusion_head_mode"] = model.head_mode
    if stage == "diffusion" and isinstance(deterministic_model, DeterministicUNet):
        payload["deterministic_model_config"] = {
            "base_channels": deterministic_model.base_channels,
            "depth": deterministic_model.depth,
            "dropout": deterministic_model.dropout,
            "time_embedding_dim": deterministic_model.time_embedding_dim,
            "deterministic_head_mode": deterministic_model.deterministic_head_mode,
        }
    torch.save(payload, destination)
    return destination


def load_checkpoint_payload(path: str | Path) -> dict[str, Any]:
    """Load and minimally validate a bundle, with actionable corruption errors."""

    source = Path(path)
    if not source.is_file():
        raise CheckpointCompatibilityError(f"Checkpoint does not exist: {source}")
    try:
        payload = torch.load(source, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise CheckpointCompatibilityError(f"Cannot load checkpoint {source}: {exc}") from exc
    if not isinstance(payload, dict):
        raise CheckpointCompatibilityError(f"Checkpoint {source} is not a UVDownscaler bundle.")
    required = {
        "schema_version",
        "stage",
        "model_state_dict",
        "model_config",
        "config",
        "training_statistics",
        "data_contract",
        "grid",
    }
    missing = sorted(required - set(payload))
    if missing:
        raise CheckpointCompatibilityError(
            f"Checkpoint {source} is missing required fields: {', '.join(missing)}."
        )
    if payload["schema_version"] != BUNDLE_SCHEMA_VERSION:
        detail = ""
        if payload["schema_version"] == 1:
            detail = " Schema 1 predates required time FiLM conditioning; retrain the checkpoint."
        elif payload["schema_version"] == 2:
            detail = (
                " Schema 2 uses the old normalization contract; run prepare-statistics and retrain."
            )
        raise CheckpointCompatibilityError(
            f"Unsupported checkpoint schema {payload['schema_version']}; "
            f"expected {BUNDLE_SCHEMA_VERSION}.{detail}"
        )
    _validate_time_contract(payload["data_contract"], source)
    return payload


def _validate_time_contract(contract: Any, source: Path) -> None:
    if not isinstance(contract, dict):
        raise CheckpointCompatibilityError(f"Checkpoint {source} has an invalid data contract.")
    if contract.get("time_feature_version") != TIME_FEATURE_VERSION:
        raise CheckpointCompatibilityError("Checkpoint time-feature encoding is incompatible.")
    if contract.get("time_feature_order") != TIME_FEATURE_ORDER:
        raise CheckpointCompatibilityError("Checkpoint time-feature order is incompatible.")
    if contract.get("normalization_version") != NORMALIZATION_VERSION:
        raise CheckpointCompatibilityError("Checkpoint normalization contract is incompatible.")


def build_model_from_payload(payload: dict[str, Any], expected_stage: Stage) -> torch.nn.Module:
    """Construct the correct model after strict stage/channel/grid-compatible checks."""

    if payload["stage"] != expected_stage:
        raise CheckpointCompatibilityError(
            f"Checkpoint stage is {payload['stage']!r}, but {expected_stage!r} was requested."
        )
    if (
        not isinstance(payload["model_config"], dict)
        or "time_embedding_dim" not in payload["model_config"]
    ):
        raise CheckpointCompatibilityError(
            "Checkpoint model configuration is missing time_embedding_dim."
        )
    model_config_values = dict(payload["model_config"])
    model_config_values.setdefault("deterministic_head_mode", "residual")
    try:
        model_config = ModelConfig(**model_config_values)
    except TypeError as exc:
        raise CheckpointCompatibilityError(
            f"Checkpoint model configuration is incompatible: {exc}"
        ) from exc
    contract = payload["data_contract"]
    _validate_time_contract(contract, Path("<payload>"))
    expected_channels = [
        "u_t-2",
        "v_t-2",
        "u_t-1",
        "v_t-1",
        "u_t",
        "v_t",
        "terrain_land_signed_log1p_normalized_sea_zero",
        "land_sea_mask",
    ]
    if contract.get("model_channels") != expected_channels:
        raise CheckpointCompatibilityError("Checkpoint input channel order is incompatible.")
    if contract.get("history_hours") != 2:
        raise CheckpointCompatibilityError(
            "Checkpoint was trained with an incompatible time history."
        )
    if expected_stage == "deterministic":
        model: torch.nn.Module = DeterministicUNet(**model_config_values)
    else:
        head_mode = payload.get("diffusion_head_mode", "shared")
        if not isinstance(head_mode, str) or head_mode not in ("shared", "land_sea"):
            raise CheckpointCompatibilityError(
                "Diffusion checkpoint has invalid diffusion_head_mode; expected 'shared' or 'land_sea'."
            )
        residual = payload.get("residual_statistics")
        if not residual or float(residual.get("sigma_data", 0.0)) <= 0:
            raise CheckpointCompatibilityError(
                "Diffusion checkpoint has no valid residual sigma_data."
            )
        model = EDMPrecond(
            sigma_data=float(residual["sigma_data"]),
            condition_channels=10,
            base_channels=model_config.base_channels,
            depth=model_config.depth,
            dropout=model_config.dropout,
            time_embedding_dim=model_config.time_embedding_dim,
            head_mode=head_mode,
        )
    try:
        model.load_state_dict(payload["model_state_dict"], strict=True)
    except RuntimeError as exc:
        raise CheckpointCompatibilityError(f"Checkpoint weights are incompatible: {exc}") from exc
    return model


def load_checkpoint_bundle(
    path: str | Path, expected_stage: Stage
) -> tuple[torch.nn.Module, TrainingStatistics, dict[str, Any]]:
    """Load model, statistics, and metadata for evaluation or prediction."""

    payload = load_checkpoint_payload(path)
    model = build_model_from_payload(payload, expected_stage)
    statistics = TrainingStatistics.from_dict(payload["training_statistics"])
    if payload["grid"].get("longitude") is None or payload["grid"].get("latitude") is None:
        raise CheckpointCompatibilityError("Checkpoint grid metadata is incomplete.")
    return model, statistics, payload


def residual_statistics_from_payload(payload: dict[str, Any]) -> ResidualStatistics:
    """Decode diffusion residual controls from a validated payload."""

    value = payload.get("residual_statistics")
    if value is None:
        raise CheckpointCompatibilityError("Checkpoint does not contain residual statistics.")
    return ResidualStatistics.from_dict(value)
