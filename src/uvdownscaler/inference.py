"""Shared deterministic/diffusion inference helpers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

import torch
from torch import Tensor

from uvdownscaler.checkpoint import load_checkpoint_bundle, residual_statistics_from_payload
from uvdownscaler.config import ProjectConfig
from uvdownscaler.data import (
    NORMALIZATION_VERSION,
    TIME_FEATURE_ORDER,
    TIME_FEATURE_VERSION,
    ResidualStatistics,
    TrainingStatistics,
    static_file_fingerprint,
)
from uvdownscaler.errors import ConfigurationError
from uvdownscaler.models.deterministic import DeterministicUNet, build_deterministic_input
from uvdownscaler.models.diffusion import EDMPrecond, sample_heun
from uvdownscaler.training import deterministic_physical_prediction

Stage = Literal["deterministic", "diffusion"]


def diffusion_batch_seed(base_seed: int, batch_index: int) -> int:
    """Derive a deterministic, non-repeating seed for one DataLoader batch."""

    if batch_index < 0:
        raise ValueError("batch_index cannot be negative.")
    return base_seed + batch_index


def resolve_device(requested: str) -> torch.device:
    """Resolve inference hardware, rejecting unavailable explicit CUDA requests."""

    if requested == "cuda" and not torch.cuda.is_available():
        raise ConfigurationError(
            "Device cuda was explicitly requested, but torch.cuda.is_available() is false."
        )
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested not in {"cpu", "cuda"}:
        raise ConfigurationError("device must be one of: auto, cpu, cuda.")
    return torch.device(requested)


class WindInference:
    """Loaded stage checkpoint capable of deterministic or ensemble prediction."""

    def __init__(
        self,
        stage: Stage,
        checkpoint_path: str,
        device: torch.device,
        diffusion_config: Mapping[str, float | int],
        config: ProjectConfig,
    ) -> None:
        model, statistics, payload = load_checkpoint_bundle(checkpoint_path, stage)
        self.stage = stage
        self.model = model.to(device).eval()
        self.statistics: TrainingStatistics = statistics
        self.payload = payload
        self.feature_set = payload["data_contract"].get("static_feature_set", "terrain-mask-v1")
        self.device = device
        checkpoint_contract = payload["data_contract"]
        expected_contract = {
            "low_res_variables": list(config.data.low_res_variables),
            "high_res_variables": list(config.data.high_res_variables),
            "history_hours": config.data.history_hours,
            "time_feature_version": TIME_FEATURE_VERSION,
            "time_feature_order": TIME_FEATURE_ORDER,
            "normalization_version": NORMALIZATION_VERSION,
            "terrain_normalization": "land_only_signed_log1p_sea_zero",
        }
        for key in (
            "low_res_variables",
            "high_res_variables",
            "history_hours",
            "time_feature_version",
            "time_feature_order",
            "normalization_version",
            "terrain_normalization",
        ):
            if checkpoint_contract.get(key) != expected_contract[key]:
                raise ConfigurationError(f"Checkpoint data contract field {key!r} is incompatible.")
        if "static_fingerprint" in checkpoint_contract:
            try:
                current_fingerprint = static_file_fingerprint(config, self.feature_set)
            except Exception as exc:
                raise ConfigurationError(
                    f"Cannot inspect static file for checkpoint compatibility: {exc}"
                ) from exc
            if checkpoint_contract["static_fingerprint"] != current_fingerprint:
                raise ConfigurationError(
                    "Static feature file fingerprint is incompatible with checkpoint."
                )
        self.deterministic: DeterministicUNet | None = None
        self.residual_statistics: ResidualStatistics | None = None
        self.diffusion_steps = int(diffusion_config["sampler_steps"])
        self.members = int(diffusion_config["ensemble_members"])
        self.member_chunk_size = int(diffusion_config.get("member_chunk_size", 1))
        self.seed = int(diffusion_config["seed"])
        self.sigma_min = float(diffusion_config["sigma_min"])
        self.sigma_max = float(diffusion_config["sigma_max"])
        self.rho = float(diffusion_config["rho"])
        if stage == "deterministic":
            if not isinstance(model, DeterministicUNet):
                raise ConfigurationError("Deterministic checkpoint has an unexpected model type.")
            self.deterministic = model
        else:
            deterministic_state = payload.get("deterministic_model_state_dict")
            if deterministic_state is None:
                raise ConfigurationError(
                    "Diffusion checkpoint does not embed the frozen deterministic model. "
                    "Retrain it with this project version."
                )
            deterministic_config = dict(
                payload.get("deterministic_model_config", payload["model_config"])
            )
            deterministic_config.setdefault("deterministic_head_mode", "residual")
            deterministic = DeterministicUNet(**deterministic_config)
            try:
                deterministic.load_state_dict(deterministic_state, strict=True)
            except RuntimeError as exc:
                raise ConfigurationError(
                    f"Embedded deterministic weights are incompatible: {exc}"
                ) from exc
            self.deterministic = deterministic.to(device).eval()
            self.residual_statistics = residual_statistics_from_payload(payload)

    @torch.no_grad()
    def deterministic_prediction(self, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        """Return physical selected prediction and normalized selected residual."""

        assert self.deterministic is not None
        moved = {key: value.to(self.device) for key, value in batch.items()}
        feature_set = getattr(self, "feature_set", "terrain-mask-v1")
        if feature_set == "terrain-mask-v1":
            return deterministic_physical_prediction(self.deterministic, moved, self.statistics)
        return deterministic_physical_prediction(
            self.deterministic, moved, self.statistics, feature_set=feature_set
        )

    @torch.no_grad()
    def deterministic_batch(self, batch: dict[str, Tensor]) -> Tensor:
        prediction, _ = self.deterministic_prediction(batch)
        return prediction

    @torch.no_grad()
    def diffusion_ensemble(
        self,
        batch: dict[str, Tensor],
        *,
        members: int | None = None,
        seed: int | None = None,
        deterministic: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return ensemble members, optionally reusing a computed deterministic pair."""

        if not isinstance(self.model, EDMPrecond) or self.residual_statistics is None:
            raise ConfigurationError("diffusion_ensemble requires a diffusion checkpoint.")
        if deterministic is None:
            deterministic_prediction, deterministic_residual = self.deterministic_prediction(batch)
        else:
            deterministic_prediction, deterministic_residual = deterministic
        moved = {key: value.to(self.device) for key, value in batch.items()}
        feature_set = getattr(self, "feature_set", "terrain-mask-v1")
        if feature_set == "terrain-mask-v1":
            base_condition = build_deterministic_input(
                moved["wind"], moved["terrain"], moved["mask"]
            )
        else:
            base_condition = build_deterministic_input(
                moved["wind"],
                moved["terrain"],
                moved["mask"],
                moved.get("distance"),
                feature_set=feature_set,
            )
        condition = torch.cat((base_condition, deterministic_residual), dim=1)
        centered_members = sample_heun(
            self.model,
            condition,
            members=self.members if members is None else members,
            steps=self.diffusion_steps,
            sigma_min=self.sigma_min,
            sigma_max=self.sigma_max,
            rho=self.rho,
            seed=self.seed if seed is None else seed,
            time_features=moved["time_features"],
            member_chunk_size=self.member_chunk_size,
            region_mask=moved["mask"],
        )
        residual_means = centered_members.new_tensor(
            [self.residual_statistics.u_mean, self.residual_statistics.v_mean]
        ).view(1, 1, 2, 1, 1)
        physical_members = deterministic_prediction.unsqueeze(0) + centered_members + residual_means
        return physical_members, physical_members.mean(dim=0)


def inference_loader_batch_size(config: ProjectConfig, stage: Stage) -> int:
    """Choose the inference DataLoader batch size for the selected stage."""

    if stage == "diffusion":
        return config.diffusion.inference_batch_size
    return config.data.batch_size
