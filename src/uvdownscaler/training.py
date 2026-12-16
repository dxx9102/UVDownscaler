"""PyTorch Lightning modules and end-to-end training orchestration."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Literal, cast

import lightning as L
import torch
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint, TQDMProgressBar
from lightning.pytorch.loggers import TensorBoardLogger
from torch import Tensor
from torch.utils.data import DataLoader

from uvdownscaler.checkpoint import load_checkpoint_bundle, save_checkpoint_bundle
from uvdownscaler.config import ProjectConfig
from uvdownscaler.data import (
    NetCDFCatalog,
    ResidualStatistics,
    TrainingStatistics,
    UVDownscalerDataset,
    data_contract,
    load_statistics,
    make_dataloader,
    statistics_provenance,
    validate_feature_batch,
)
from uvdownscaler.errors import ConfigurationError, DataValidationError
from uvdownscaler.models.deterministic import (
    DeterministicLossBreakdown,
    DeterministicUNet,
    build_deterministic_input,
    compose_deterministic,
    deterministic_loss_breakdown,
)
from uvdownscaler.models.diffusion import EDMPrecond, edm_training_loss, sample_noise_sigmas
from uvdownscaler.residual_statistics import (
    load_or_compute_residual_statistics,
    residual_statistics_cache_path,
    residual_statistics_identity,
    residual_statistics_match,
)


def normalize_wind(values: Tensor, statistics: TrainingStatistics) -> Tensor:
    """Normalize physical ``[...,2,H,W]`` wind with channel-wise training statistics."""

    means = values.new_tensor([statistics.target_wind.u_mean, statistics.target_wind.v_mean]).view(
        *([1] * (values.ndim - 3)), 2, 1, 1
    )
    stds = values.new_tensor([statistics.target_wind.u_std, statistics.target_wind.v_std]).view(
        *([1] * (values.ndim - 3)), 2, 1, 1
    )
    return (values - means) / stds


def unnormalize_wind(values: Tensor, statistics: TrainingStatistics) -> Tensor:
    """Convert normalized wind to physical units using train-only statistics."""

    means = values.new_tensor([statistics.target_wind.u_mean, statistics.target_wind.v_mean]).view(
        *([1] * (values.ndim - 3)), 2, 1, 1
    )
    stds = values.new_tensor([statistics.target_wind.u_std, statistics.target_wind.v_std]).view(
        *([1] * (values.ndim - 3)), 2, 1, 1
    )
    return values * stds + means


class UVDataModule(L.LightningDataModule):
    """Lightning data module wrapping the online random-access NetCDF datasets."""

    def __init__(
        self,
        config: ProjectConfig,
        statistics: TrainingStatistics | None = None,
        *,
        batch_size: int | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.statistics = statistics
        self.batch_size = config.data.batch_size if batch_size is None else batch_size
        self.catalog: NetCDFCatalog | None = None
        self.train_dataset: UVDownscalerDataset | None = None
        self.val_dataset: UVDownscalerDataset | None = None
        self.test_dataset: UVDownscalerDataset | None = None

    def setup(self, stage: str | None = None) -> None:
        if self.statistics is None:
            raise DataValidationError(
                "Training statistics must be computed from the train split before setup."
            )
        if self.catalog is None:
            self.catalog = NetCDFCatalog(self.config)
        if stage in {None, "fit"} and self.train_dataset is None:
            self.train_dataset = UVDownscalerDataset(self.catalog, "train", self.statistics)
        if stage in {None, "fit"} and self.val_dataset is None:
            self.val_dataset = UVDownscalerDataset(self.catalog, "val", self.statistics)
        if stage in {None, "test"} and self.test_dataset is None:
            self.test_dataset = UVDownscalerDataset(self.catalog, "test", self.statistics)
        self.catalog.log_high_res_cache_summary()

    def train_dataloader(self) -> DataLoader[dict[str, Tensor]]:
        assert self.train_dataset is not None
        return make_dataloader(
            self.train_dataset, self.config, shuffle=True, batch_size=self.batch_size
        )

    def val_dataloader(self) -> DataLoader[dict[str, Tensor]]:
        assert self.val_dataset is not None
        return make_dataloader(
            self.val_dataset, self.config, shuffle=False, batch_size=self.batch_size
        )

    def test_dataloader(self) -> DataLoader[dict[str, Tensor]]:
        assert self.test_dataset is not None
        return make_dataloader(
            self.test_dataset, self.config, shuffle=False, batch_size=self.batch_size
        )


def _optimizer_and_scheduler(
    module: L.LightningModule, learning_rate: float, weight_decay: float, max_epochs: int
) -> dict[str, Any]:
    optimizer = torch.optim.AdamW(
        (parameter for parameter in module.parameters() if parameter.requires_grad),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
    return {
        "optimizer": optimizer,
        "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
    }


class DeterministicLightningModule(L.LightningModule):
    """Stage-one masked land/sea residual trainer."""

    def __init__(self, config: ProjectConfig, statistics: TrainingStatistics) -> None:
        super().__init__()
        self.config = config
        self.statistics = statistics
        self.model = DeterministicUNet(
            base_channels=config.model.base_channels,
            depth=config.model.depth,
            dropout=config.model.dropout,
            time_embedding_dim=config.model.time_embedding_dim,
            deterministic_head_mode=config.model.deterministic_head_mode,
            input_channels=9
            if config.data.static_feature_set == "terrain-mask-coast-distance-v1"
            else 8,
        )
        self._validation_squared_error = 0.0
        self._validation_element_count = 0
        self._validation_vector_squared_error = {"all": 0.0, "land": 0.0, "sea": 0.0}
        self._validation_vector_cell_count = {"all": 0.0, "land": 0.0, "sea": 0.0}
        self._validation_sea_high_wind_vector_squared_error = 0.0
        self._validation_sea_high_wind_speed_squared_error = 0.0
        self._validation_sea_high_wind_cell_count = 0.0
        self.save_hyperparameters(ignore=["statistics"])

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        contract = data_contract(self.config)
        checkpoint["static_feature_set"] = self.config.data.static_feature_set
        checkpoint["model_channels"] = contract["model_channels"]
        checkpoint["static_fingerprint"] = contract["static_fingerprint"]

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        expected = data_contract(self.config)
        fields = ("static_feature_set", "model_channels", "static_fingerprint")
        if all(field not in checkpoint for field in fields):
            if self.config.data.static_feature_set == "terrain-mask-v1":
                return
            raise ConfigurationError("Checkpoint lacks static-feature contract for new features.")
        for field in fields:
            if checkpoint.get(field) != expected[field]:
                raise ConfigurationError(f"Lightning checkpoint {field} is incompatible.")

    def _model_input(self, batch: dict[str, Tensor]) -> Tensor:
        validate_feature_batch(batch, self.config.data.static_feature_set)
        return build_deterministic_input(
            batch["wind"],
            batch["terrain"],
            batch["mask"],
            batch.get("distance"),
            feature_set=self.config.data.static_feature_set,
        )

    def _deterministic_loss_breakdown(
        self,
        batch: dict[str, Tensor],
        residual_prediction: Tensor,
        *,
        gradient_weight: float,
        normalized_prediction: Tensor | None = None,
    ) -> DeterministicLossBreakdown:
        use_physical_losses = (
            self.config.deterministic.vector_loss_weight > 0
            or self.config.deterministic.direction_loss_weight > 0
            or self.config.deterministic.speed_loss_weight > 0
            or self.config.deterministic.sea_high_wind_speed_loss_weight > 0
        )
        physical_prediction = None
        if use_physical_losses:
            if normalized_prediction is None:
                normalized_prediction = compose_deterministic(
                    batch["baseline"],
                    residual_prediction,
                    batch["mask"],
                    head_mode=self.config.model.deterministic_head_mode,
                )
            physical_prediction = unnormalize_wind(normalized_prediction, self.statistics)
        return deterministic_loss_breakdown(
            residual_prediction,
            batch["target"] - batch["baseline"],
            batch["mask"],
            gradient_weight=gradient_weight,
            vector_loss_weight=self.config.deterministic.vector_loss_weight,
            direction_loss_weight=self.config.deterministic.direction_loss_weight,
            speed_loss_weight=self.config.deterministic.speed_loss_weight,
            direction_min_speed_mps=self.config.deterministic.direction_min_speed_mps,
            vector_scale_mps=math.hypot(
                self.statistics.target_wind.u_std,
                self.statistics.target_wind.v_std,
            ),
            physical_prediction=physical_prediction,
            physical_target=batch["raw_target"] if use_physical_losses else None,
            baseline=batch["baseline"],
            head_mode=self.config.model.deterministic_head_mode,
            residual_orthogonality_weight=self.config.deterministic.residual_orthogonality_weight,
            scale_identity_weight=self.config.deterministic.scale_identity_weight,
            sea_high_wind_speed_loss_weight=self.config.deterministic.sea_high_wind_speed_loss_weight,
            sea_high_wind_start_mps=self.config.deterministic.sea_high_wind_start_mps,
            sea_high_wind_full_weight_mps=self.config.deterministic.sea_high_wind_full_weight_mps,
        )

    def training_step(self, batch: dict[str, Tensor], batch_index: int) -> Tensor:
        del batch_index
        residual_prediction = self.model(self._model_input(batch), batch["time_features"])
        breakdown = self._deterministic_loss_breakdown(
            batch,
            residual_prediction,
            gradient_weight=self.config.deterministic.gradient_loss_weight,
        )
        batch_size = batch["mask"].shape[0]
        self.log("train_loss", breakdown.total, prog_bar=True, batch_size=batch_size)
        self.log("train_land_loss", breakdown.land, batch_size=batch_size)
        self.log("train_sea_loss", breakdown.sea, batch_size=batch_size)
        self.log("train_base_loss", breakdown.base, batch_size=batch_size)
        self.log("train_vector_loss", breakdown.vector, batch_size=batch_size)
        self.log("train_direction_loss", breakdown.direction, batch_size=batch_size)
        self.log("train_speed_loss", breakdown.speed, batch_size=batch_size)
        self.log(
            "train_sea_high_wind_speed_loss",
            breakdown.sea_high_wind_speed,
            batch_size=batch_size,
        )
        if self.config.model.deterministic_head_mode in {"scale_residual", "sea_scale_residual"}:
            self.log(
                "train_residual_orthogonality_loss",
                breakdown.residual_orthogonality,
                batch_size=batch_size,
            )
            self.log("train_scale_identity_loss", breakdown.scale_identity, batch_size=batch_size)
            self.log(
                "train_residual_orthogonality_raw",
                breakdown.residual_orthogonality_raw.detach(),
                batch_size=batch_size,
            )
            self.log(
                "train_scale_identity_raw",
                breakdown.scale_identity_raw.detach(),
                batch_size=batch_size,
            )
            self.log("train_scale_mean", breakdown.scale_mean, batch_size=batch_size)
            self.log("train_scale_std", breakdown.scale_std, batch_size=batch_size)
            self.log(
                "train_land_scale_mean", breakdown.land_scale_mean.detach(), batch_size=batch_size
            )
            self.log(
                "train_land_scale_std", breakdown.land_scale_std.detach(), batch_size=batch_size
            )
            self.log(
                "train_sea_scale_mean", breakdown.sea_scale_mean.detach(), batch_size=batch_size
            )
            self.log("train_sea_scale_std", breakdown.sea_scale_std.detach(), batch_size=batch_size)
        return breakdown.total

    def validation_step(self, batch: dict[str, Tensor], batch_index: int) -> Tensor:
        del batch_index
        residual_prediction = self.model(self._model_input(batch), batch["time_features"])
        prediction = compose_deterministic(
            batch["baseline"],
            residual_prediction,
            batch["mask"],
            head_mode=self.config.model.deterministic_head_mode,
        )
        breakdown = self._deterministic_loss_breakdown(
            batch,
            residual_prediction,
            gradient_weight=0.0,
            normalized_prediction=prediction,
        )
        normalized_error = prediction.detach().double() - batch["target"].detach().double()
        self._validation_squared_error += float(normalized_error.square().sum().item())
        self._validation_element_count += normalized_error.numel()
        physical_prediction = unnormalize_wind(prediction.detach(), self.statistics)
        physical_error = physical_prediction.double() - batch["raw_target"].detach().double()
        squared_vector_error = physical_error.square().sum(dim=1, keepdim=True)
        land_valid = (batch["mask"][:, :1] > 0.5).to(squared_vector_error.dtype)
        sea_valid = 1.0 - land_valid
        target_speed = torch.linalg.vector_norm(batch["raw_target"].double(), dim=1, keepdim=True)
        high_wind_valid = sea_valid * (
            target_speed >= self.config.deterministic.sea_high_wind_full_weight_mps
        ).to(sea_valid.dtype)
        prediction_speed = torch.linalg.vector_norm(
            physical_prediction.double(), dim=1, keepdim=True
        )
        self._validation_sea_high_wind_vector_squared_error += float(
            (squared_vector_error * high_wind_valid).sum().item()
        )
        self._validation_sea_high_wind_speed_squared_error += float(
            ((prediction_speed - target_speed).square() * high_wind_valid).sum().item()
        )
        self._validation_sea_high_wind_cell_count += float(high_wind_valid.sum().item())
        all_valid = torch.ones_like(land_valid)
        for region, validity in (
            ("all", all_valid),
            ("land", land_valid),
            ("sea", sea_valid),
        ):
            self._validation_vector_squared_error[region] += float(
                (squared_vector_error * validity).sum().item()
            )
            self._validation_vector_cell_count[region] += float(validity.sum().item())
        batch_size = batch["mask"].shape[0]
        self.log(
            "val_loss",
            breakdown.total,
            prog_bar=True,
            batch_size=batch_size,
            sync_dist=True,
        )
        self.log(
            "val_base_loss",
            breakdown.base,
            batch_size=batch_size,
            sync_dist=True,
        )
        self.log(
            "val_vector_loss",
            breakdown.vector,
            batch_size=batch_size,
            sync_dist=True,
        )
        self.log(
            "val_direction_loss",
            breakdown.direction,
            batch_size=batch_size,
            sync_dist=True,
        )
        self.log(
            "val_speed_loss",
            breakdown.speed,
            batch_size=batch_size,
            sync_dist=True,
        )
        self.log(
            "val_sea_high_wind_speed_loss",
            breakdown.sea_high_wind_speed,
            batch_size=batch_size,
            sync_dist=True,
        )
        if self.config.model.deterministic_head_mode in {"scale_residual", "sea_scale_residual"}:
            self.log(
                "val_residual_orthogonality_loss",
                breakdown.residual_orthogonality,
                batch_size=batch_size,
                sync_dist=True,
            )
            self.log(
                "val_scale_identity_loss",
                breakdown.scale_identity,
                batch_size=batch_size,
                sync_dist=True,
            )
            self.log(
                "val_residual_orthogonality_raw",
                breakdown.residual_orthogonality_raw.detach(),
                batch_size=batch_size,
                sync_dist=True,
            )
            self.log(
                "val_scale_identity_raw",
                breakdown.scale_identity_raw.detach(),
                batch_size=batch_size,
                sync_dist=True,
            )
            self.log("val_scale_mean", breakdown.scale_mean, batch_size=batch_size, sync_dist=True)
            self.log("val_scale_std", breakdown.scale_std, batch_size=batch_size, sync_dist=True)
            self.log(
                "val_land_scale_mean",
                breakdown.land_scale_mean.detach(),
                batch_size=batch_size,
                sync_dist=True,
            )
            self.log(
                "val_land_scale_std",
                breakdown.land_scale_std.detach(),
                batch_size=batch_size,
                sync_dist=True,
            )
            self.log(
                "val_sea_scale_mean",
                breakdown.sea_scale_mean.detach(),
                batch_size=batch_size,
                sync_dist=True,
            )
            self.log(
                "val_sea_scale_std",
                breakdown.sea_scale_std.detach(),
                batch_size=batch_size,
                sync_dist=True,
            )
        return breakdown.total

    def on_validation_epoch_start(self) -> None:
        self._validation_squared_error = 0.0
        self._validation_element_count = 0
        self._validation_vector_squared_error = {"all": 0.0, "land": 0.0, "sea": 0.0}
        self._validation_vector_cell_count = {"all": 0.0, "land": 0.0, "sea": 0.0}
        self._validation_sea_high_wind_vector_squared_error = 0.0
        self._validation_sea_high_wind_speed_squared_error = 0.0
        self._validation_sea_high_wind_cell_count = 0.0

    def on_validation_epoch_end(self) -> None:
        totals = torch.tensor(
            [
                self._validation_squared_error,
                self._validation_element_count,
                self._validation_vector_squared_error["all"],
                self._validation_vector_squared_error["land"],
                self._validation_vector_squared_error["sea"],
                self._validation_vector_cell_count["all"],
                self._validation_vector_cell_count["land"],
                self._validation_vector_cell_count["sea"],
                self._validation_sea_high_wind_vector_squared_error,
                self._validation_sea_high_wind_speed_squared_error,
                self._validation_sea_high_wind_cell_count,
            ],
            dtype=torch.float64,
            device=self.device,
        )
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(totals, op=torch.distributed.ReduceOp.SUM)
        if totals[1].item() == 0:
            raise RuntimeError("Validation epoch produced no normalized wind elements.")
        if (totals[5:8] == 0).any():
            raise RuntimeError("Validation epoch produced no vector-error cells for all/land/sea.")
        normalized_rmse = torch.sqrt(totals[0] / totals[1])
        all_vector_rmse = torch.sqrt(totals[2] / totals[5])
        land_vector_rmse = torch.sqrt(totals[3] / totals[6])
        sea_vector_rmse = torch.sqrt(totals[4] / totals[7])
        high_count = totals[10]
        high_vector_rmse = torch.where(
            high_count > 0,
            torch.sqrt(totals[8] / high_count),
            torch.full_like(high_count, float("nan")),
        )
        high_speed_rmse = torch.where(
            high_count > 0,
            torch.sqrt(totals[9] / high_count),
            torch.full_like(high_count, float("nan")),
        )
        self.log("val_vector_rmse", all_vector_rmse, prog_bar=True, sync_dist=False)
        self.log("val_land_vector_rmse", land_vector_rmse, sync_dist=False)
        self.log("val_sea_vector_rmse", sea_vector_rmse, sync_dist=False)
        self.log("val_normalized_rmse", normalized_rmse, sync_dist=False)
        self.log("val_sea_high_wind_vector_rmse", high_vector_rmse, sync_dist=False)
        self.log("val_sea_high_wind_speed_rmse", high_speed_rmse, sync_dist=False)
        self.log("val_sea_high_wind_cell_count", high_count, sync_dist=False)

    def configure_optimizers(self) -> Any:
        return _optimizer_and_scheduler(
            self,
            self.config.deterministic.learning_rate,
            self.config.deterministic.weight_decay,
            self.config.deterministic.max_epochs,
        )


def _selected_residual(residual: Tensor, mask: Tensor) -> Tensor:
    return torch.where(mask > 0.5, residual[:, :2], residual[:, 2:])


@torch.no_grad()
def deterministic_physical_prediction(
    deterministic: DeterministicUNet,
    batch: dict[str, Tensor],
    statistics: TrainingStatistics,
    *,
    feature_set: str = "terrain-mask-v1",
) -> tuple[Tensor, Tensor]:
    """Return physical deterministic prediction and its normalized combined residual."""

    model_input = build_deterministic_input(
        batch["wind"],
        batch["terrain"],
        batch["mask"],
        batch.get("distance"),
        feature_set=feature_set,
    )
    residual = deterministic(model_input, batch["time_features"])
    prediction_normalized = compose_deterministic(
        batch["baseline"],
        residual,
        batch["mask"],
        head_mode=deterministic.deterministic_head_mode,
    )
    selected_normalized = prediction_normalized - batch["baseline"]
    return unnormalize_wind(prediction_normalized, statistics), selected_normalized


def _compute_residual_statistics_with_count(
    deterministic: DeterministicUNet,
    dataloader: DataLoader[dict[str, Tensor]],
    statistics: TrainingStatistics,
    device: torch.device,
    feature_set: str = "terrain-mask-v1",
) -> tuple[ResidualStatistics, int]:
    """Compute truth-minus-prediction centering and EDM scale over train targets."""

    deterministic.eval().to(device)
    sum_residual = torch.zeros(2, dtype=torch.float64, device=device)
    sum_square = torch.zeros(2, dtype=torch.float64, device=device)
    count = 0
    for batch in dataloader:
        moved = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
        prediction, _ = deterministic_physical_prediction(
            deterministic, moved, statistics, feature_set=feature_set
        )
        residual = moved["raw_target"] - prediction
        sum_residual += residual.double().sum(dim=(0, 2, 3))
        sum_square += residual.double().square().sum(dim=(0, 2, 3))
        count += residual.shape[0] * residual.shape[2] * residual.shape[3]
    means = sum_residual / count
    variances = (sum_square / count - means**2).clamp_min(0.0)
    sigma_data = float(torch.sqrt(variances.mean()))
    if not math.isfinite(sigma_data) or sigma_data <= torch.finfo(torch.float32).eps:
        raise DataValidationError("Computed deterministic residual sigma_data is invalid.")
    return ResidualStatistics(float(means[0]), float(means[1]), sigma_data), count


def compute_residual_statistics(
    deterministic: DeterministicUNet,
    dataloader: DataLoader[dict[str, Tensor]],
    statistics: TrainingStatistics,
    device: torch.device,
) -> ResidualStatistics:
    """Compute truth-minus-prediction residual statistics over train targets."""

    result, _ = _compute_residual_statistics_with_count(
        deterministic, dataloader, statistics, device
    )
    return result


class DiffusionLightningModule(L.LightningModule):
    """Stage-two EDM residual diffusion with a frozen deterministic model."""

    def __init__(
        self,
        config: ProjectConfig,
        statistics: TrainingStatistics,
        deterministic: DeterministicUNet,
        residual_statistics: ResidualStatistics,
        residual_statistics_identity: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.statistics = statistics
        self.deterministic = deterministic
        self.deterministic.eval()
        for parameter in self.deterministic.parameters():
            parameter.requires_grad_(False)
        self.residual_statistics = residual_statistics
        self.residual_statistics_identity = residual_statistics_identity
        self.denoiser = EDMPrecond(
            sigma_data=residual_statistics.sigma_data,
            condition_channels=(
                11 if config.data.static_feature_set == "terrain-mask-coast-distance-v1" else 10
            ),
            base_channels=config.model.base_channels,
            depth=config.model.depth,
            dropout=config.model.dropout,
            time_embedding_dim=config.model.time_embedding_dim,
            head_mode=config.diffusion.head_mode,
        )
        self.save_hyperparameters(ignore=["statistics", "deterministic", "residual_statistics"])

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        if self.residual_statistics_identity is None:
            raise DataValidationError(
                "Residual statistics identity is required to save diffusion checkpoints."
            )
        checkpoint["residual_statistics_identity"] = self.residual_statistics_identity
        checkpoint["residual_statistics"] = self.residual_statistics.to_dict()
        checkpoint["diffusion_head_mode"] = self.denoiser.head_mode
        contract = data_contract(self.config)
        checkpoint["static_feature_set"] = self.config.data.static_feature_set
        checkpoint["model_channels"] = contract["model_channels"]
        checkpoint["static_fingerprint"] = contract["static_fingerprint"]

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        contract = data_contract(self.config)
        fields = ("static_feature_set", "model_channels", "static_fingerprint")
        if all(field not in checkpoint for field in fields):
            if self.config.data.static_feature_set != "terrain-mask-v1":
                raise ConfigurationError(
                    "Checkpoint lacks static-feature contract for new features."
                )
        else:
            for field in fields:
                if checkpoint.get(field) != contract[field]:
                    raise ConfigurationError(f"Lightning checkpoint {field} is incompatible.")
        checkpoint_head_mode = checkpoint.get("diffusion_head_mode", "shared")
        if not isinstance(checkpoint_head_mode, str) or checkpoint_head_mode not in (
            "shared",
            "land_sea",
        ):
            raise ConfigurationError(
                "Diffusion Lightning checkpoint has invalid diffusion_head_mode; "
                "expected 'shared' or 'land_sea'."
            )
        if checkpoint_head_mode != self.denoiser.head_mode:
            raise ConfigurationError(
                "Diffusion Lightning checkpoint diffusion_head_mode "
                f"{checkpoint_head_mode!r} does not match configured mode "
                f"{self.denoiser.head_mode!r}."
            )
        if self.residual_statistics_identity is None:
            raise DataValidationError(
                "Residual statistics identity is required to resume diffusion training."
            )
        residual_statistics_match(
            self.residual_statistics_identity, self.residual_statistics, checkpoint
        )

    def train(self, mode: bool = True) -> DiffusionLightningModule:
        super().train(mode)
        self.deterministic.eval()
        return self

    def diffusion_batch(self, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor, Tensor]:
        """Build centered residuals and contract-defined diffusion conditions."""

        prediction, deterministic_residual = deterministic_physical_prediction(
            self.deterministic,
            batch,
            self.statistics,
            feature_set=self.config.data.static_feature_set,
        )
        base_condition = build_deterministic_input(
            batch["wind"],
            batch["terrain"],
            batch["mask"],
            batch.get("distance"),
            feature_set=self.config.data.static_feature_set,
        )
        condition = torch.cat((base_condition, deterministic_residual), dim=1)
        centered_target = batch["raw_target"] - prediction
        centered_target = centered_target - centered_target.new_tensor(
            [self.residual_statistics.u_mean, self.residual_statistics.v_mean]
        ).view(1, 2, 1, 1)
        return centered_target, condition, torch.ones_like(batch["mask"])

    def training_step(self, batch: dict[str, Tensor], batch_index: int) -> Tensor:
        del batch_index
        target, condition, validity = self.diffusion_batch(batch)
        sigmas = sample_noise_sigmas(
            target.shape[0],
            p_mean=self.config.diffusion.p_mean,
            p_std=self.config.diffusion.p_std,
            device=target.device,
        )
        loss = edm_training_loss(
            self.denoiser,
            target,
            sigmas,
            condition,
            batch["time_features"],
            validity,
            batch["mask"],
        )
        gradient_weight = self.config.diffusion.gradient_loss_weight
        if gradient_weight > 0:
            sigma_view = sigmas.view(-1, 1, 1, 1)
            noisy = target + torch.randn_like(target) * sigma_view
            prediction = self.denoiser(
                noisy, sigmas, condition, batch["time_features"], batch["mask"]
            )
            gradient_loss = (
                (prediction[..., :, 1:] - prediction[..., :, :-1])
                - (target[..., :, 1:] - target[..., :, :-1])
            ).abs().mean() + (
                (prediction[..., 1:, :] - prediction[..., :-1, :])
                - (target[..., 1:, :] - target[..., :-1, :])
            ).abs().mean()
            loss = loss + gradient_weight * gradient_loss
        self.log("train_loss", loss, prog_bar=True, batch_size=target.shape[0])
        return loss

    def validation_step(self, batch: dict[str, Tensor], batch_index: int) -> Tensor:
        del batch_index
        target, condition, validity = self.diffusion_batch(batch)
        sigmas = sample_noise_sigmas(
            target.shape[0],
            p_mean=self.config.diffusion.p_mean,
            p_std=self.config.diffusion.p_std,
            device=target.device,
        )
        loss = edm_training_loss(
            self.denoiser,
            target,
            sigmas,
            condition,
            batch["time_features"],
            validity,
        )
        self.log(
            "val_loss",
            loss,
            prog_bar=True,
            batch_size=target.shape[0],
            sync_dist=True,
        )
        return loss

    def configure_optimizers(self) -> Any:
        return _optimizer_and_scheduler(
            self,
            self.config.diffusion.learning_rate,
            self.config.diffusion.weight_decay,
            self.config.diffusion.max_epochs,
        )


def validate_accelerator(config: ProjectConfig) -> None:
    """Fail explicitly when GPU was requested but is unavailable."""

    if config.training.accelerator == "gpu" and not torch.cuda.is_available():
        raise ConfigurationError(
            "training.accelerator=gpu was explicitly requested, but torch.cuda.is_available() "
            "is false. No CPU fallback is performed."
        )
    if config.training.accelerator not in {"gpu", "cpu"}:
        raise ConfigurationError("training.accelerator must be 'gpu' or 'cpu'.")


def _make_trainer(config: ProjectConfig, stage: Literal["deterministic", "diffusion"]) -> L.Trainer:
    validate_accelerator(config)
    devices = config.training.devices
    if isinstance(devices, int):
        device_count = devices
        lightning_devices: list[int] | str | int = devices
    elif isinstance(devices, str):
        if devices != "auto":
            raise ConfigurationError("training.devices must be an integer, tuple, or 'auto'.")
        device_count = max(torch.cuda.device_count(), 1)
        lightning_devices = devices
    else:
        device_count = len(devices)
        lightning_devices = list(devices)
    if config.training.accelerator == "gpu" and torch.cuda.device_count() < device_count:
        raise ConfigurationError(
            f"Configured {device_count} GPU devices, but only {torch.cuda.device_count()} are visible."
        )
    checkpoint_dir = Path(config.training.checkpoint_dir) / stage
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    monitor = "val_vector_rmse" if stage == "deterministic" else "val_loss"
    callbacks = [
        EarlyStopping(
            monitor=monitor,
            patience=(
                config.deterministic.early_stopping_patience
                if stage == "deterministic"
                else config.diffusion.early_stopping_patience
            ),
            mode="min",
        ),
        ModelCheckpoint(
            dirpath=checkpoint_dir,
            filename=f"{stage}-best-{{epoch:03d}}-{{{monitor}:.5f}}",
            monitor=monitor,
            mode="min",
            save_top_k=1,
            save_last=True,
        ),
        TQDMProgressBar(refresh_rate=config.training.progress_bar_refresh_rate),
    ]
    logger = TensorBoardLogger(config.training.log_dir, name=stage)
    return L.Trainer(
        accelerator=config.training.accelerator,
        devices=lightning_devices,
        strategy="ddp" if device_count > 1 else "auto",
        precision=cast(Any, config.training.precision),
        max_epochs=(
            config.deterministic.max_epochs
            if stage == "deterministic"
            else config.diffusion.max_epochs
        ),
        callbacks=callbacks,
        logger=logger,
        log_every_n_steps=config.training.log_every_n_steps,
        deterministic=False,
    )


def _load_best_weights(trainer: L.Trainer, module: L.LightningModule) -> None:
    callback = trainer.checkpoint_callback
    if isinstance(callback, ModelCheckpoint) and callback.best_model_path:
        checkpoint = torch.load(callback.best_model_path, map_location="cpu", weights_only=False)
        module.load_state_dict(checkpoint["state_dict"])


def residual_computation_device(config: ProjectConfig) -> torch.device:
    """Choose residual-statistics hardware from configuration, not CUDA availability."""

    if config.training.accelerator != "gpu":
        return torch.device("cpu")
    raw_local_rank = os.environ.get("LOCAL_RANK", "0")
    try:
        local_rank = int(raw_local_rank)
    except ValueError as exc:
        raise ConfigurationError(
            f"LOCAL_RANK must be an integer, received {raw_local_rank!r}."
        ) from exc
    if local_rank < 0:
        raise ConfigurationError(f"LOCAL_RANK cannot be negative, received {local_rank}.")
    return torch.device(f"cuda:{local_rank}")


def prepare_residual_statistics(
    config: ProjectConfig,
    *,
    checkpoint_path: str | Path | None = None,
    force: bool = False,
) -> tuple[ResidualStatistics, Path, int, bool]:
    """Load or compute the reusable residual statistics cache for diffusion training."""

    checkpoint = Path(checkpoint_path or config.training.deterministic_checkpoint).expanduser()
    deterministic, statistics, _ = load_checkpoint_bundle(checkpoint, "deterministic")
    if not isinstance(deterministic, DeterministicUNet):
        raise ConfigurationError("Loaded deterministic bundle has an unexpected model type.")
    catalog = NetCDFCatalog(config)
    return _prepare_residual_statistics_for_catalog(
        config, checkpoint, deterministic, statistics, catalog, force=force
    )


def _prepare_residual_statistics_for_catalog(
    config: ProjectConfig,
    checkpoint: str | Path,
    deterministic: DeterministicUNet,
    statistics: TrainingStatistics,
    catalog: NetCDFCatalog,
    *,
    force: bool,
    identity: dict[str, Any] | None = None,
) -> tuple[ResidualStatistics, Path, int, bool]:
    """Reuse already loaded inputs when preparing statistics during training."""

    train_times = [str(value) for value in catalog.times_for_split("train")]
    if identity is None:
        identity = residual_statistics_identity(
            deterministic_checkpoint=checkpoint,
            data_root=catalog.root,
            training_times=train_times,
            data_provenance=statistics_provenance(catalog),
        )
    residual_device = residual_computation_device(config)
    cache_dir = Path(config.diffusion.residual_statistics_dir).expanduser()
    cache_path = residual_statistics_cache_path(cache_dir, identity)

    def compute() -> tuple[ResidualStatistics, int]:
        validate_accelerator(config)
        print(f"Computing residual statistics from train split; cache={cache_path}", flush=True)
        dataset = UVDownscalerDataset(catalog, "train", statistics)
        residual_loader = DataLoader(
            dataset,
            batch_size=config.diffusion.train_batch_size,
            shuffle=False,
            num_workers=0,
            generator=torch.Generator().manual_seed(config.training.seed),
        )
        return _compute_residual_statistics_with_count(
            deterministic,
            residual_loader,
            statistics,
            residual_device,
            config.data.static_feature_set,
        )

    result, sample_count, reused = load_or_compute_residual_statistics(
        cache_dir, identity, compute, force=force
    )
    action = "Reused" if reused else "Computed"
    print(
        f"{action} residual statistics: u_mean={result.u_mean:.8g}, "
        f"v_mean={result.v_mean:.8g}, sigma_data={result.sigma_data:.8g}, "
        f"cell_count={sample_count}, train_time_count={len(train_times)}, cache={cache_path}"
    )
    return result, cache_path, sample_count, reused


def train_stage(config: ProjectConfig, stage: Literal["deterministic", "diffusion"]) -> Path:
    """Run one training stage and write its canonical portable bundle."""

    L.seed_everything(config.training.seed, workers=True)
    catalog = NetCDFCatalog(config)
    if stage == "deterministic":
        statistics = load_statistics(catalog)
        assert statistics is not None
        datamodule = UVDataModule(config, statistics)
        deterministic_module = DeterministicLightningModule(config, statistics)
        trainer = _make_trainer(config, stage)
        trainer.fit(
            deterministic_module,
            datamodule=datamodule,
            ckpt_path=config.training.resume,
        )
        if trainer.is_global_zero:
            _load_best_weights(trainer, deterministic_module)
            return save_checkpoint_bundle(
                config.training.deterministic_checkpoint,
                stage=stage,
                model=deterministic_module.model,
                config=config,
                statistics=statistics,
                latitude=catalog.high_lat,
                longitude=catalog.high_lon,
            )
        return Path(config.training.deterministic_checkpoint)

    deterministic, statistics, _ = load_checkpoint_bundle(
        config.training.deterministic_checkpoint, "deterministic"
    )
    if not isinstance(deterministic, DeterministicUNet):
        raise ConfigurationError("Loaded deterministic bundle has an unexpected model type.")
    datamodule = UVDataModule(config, statistics, batch_size=config.diffusion.train_batch_size)
    identity = residual_statistics_identity(
        deterministic_checkpoint=config.training.deterministic_checkpoint,
        data_root=catalog.root,
        training_times=[str(value) for value in catalog.times_for_split("train")],
        data_provenance=statistics_provenance(catalog),
    )
    residual_statistics, _, _, _ = _prepare_residual_statistics_for_catalog(
        config,
        config.training.deterministic_checkpoint,
        deterministic,
        statistics,
        catalog,
        force=False,
        identity=identity,
    )
    datamodule.catalog = catalog
    datamodule.setup("fit")
    diffusion_module = DiffusionLightningModule(
        config, statistics, deterministic, residual_statistics, identity
    )
    trainer = _make_trainer(config, stage)
    trainer.fit(
        diffusion_module,
        datamodule=datamodule,
        ckpt_path=config.training.resume,
    )
    if trainer.is_global_zero:
        _load_best_weights(trainer, diffusion_module)
        return save_checkpoint_bundle(
            config.training.diffusion_checkpoint,
            stage=stage,
            model=diffusion_module.denoiser,
            config=config,
            statistics=statistics,
            latitude=catalog.high_lat,
            longitude=catalog.high_lon,
            residual_statistics=residual_statistics,
            deterministic_model=deterministic,
        )
    return Path(config.training.diffusion_checkpoint)
