"""Deterministic and ensemble evaluation metrics."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader

from uvdownscaler.config import ProjectConfig
from uvdownscaler.data import (
    NetCDFCatalog,
    UVDownscalerDataset,
    close_worker_files,
    parse_time_bound,
)
from uvdownscaler.inference import (
    Stage,
    WindInference,
    diffusion_batch_seed,
    inference_loader_batch_size,
    resolve_device,
)
from uvdownscaler.portable_paths import artifact_path


@dataclass
class _RegionAccumulator:
    count: int = 0
    cell_count: int = 0
    absolute_error: float = 0.0
    vector_squared_error: float = 0.0
    u_bias: float = 0.0
    v_bias: float = 0.0
    wind_squared_error: float = 0.0
    wind_direction_absolute_error: float = 0.0
    wind_direction_squared_error: float = 0.0
    wind_direction_count: int = 0
    fair_crps: float = 0.0
    fair_crps_count: int = 0
    spread_skill_count: int = 0
    spread_sum: float = 0.0
    skill_sum: float = 0.0
    spread_square_sum: float = 0.0
    skill_square_sum: float = 0.0
    spread_skill_product: float = 0.0

    def add_deterministic(
        self,
        prediction: Tensor,
        target: Tensor,
        validity: Tensor,
        wind_direction_min_speed: float,
    ) -> None:
        valid = validity.expand_as(prediction)
        count = int(valid.sum().item())
        if count == 0:
            return
        error = prediction - target
        self.count += count
        self.cell_count += int(validity.sum().item())
        self.absolute_error += float((error.abs() * valid).sum().item())
        self.vector_squared_error += float(
            (error.square().sum(dim=1, keepdim=True) * validity).sum().item()
        )
        self.u_bias += float((error[:, 0:1] * validity).sum().item())
        self.v_bias += float((error[:, 1:2] * validity).sum().item())
        wind_error = torch.linalg.vector_norm(
            prediction, dim=1, keepdim=True
        ) - torch.linalg.vector_norm(target, dim=1, keepdim=True)
        self.wind_squared_error += float((wind_error.square() * validity).sum().item())

        target_speed = torch.linalg.vector_norm(target, dim=1, keepdim=True)
        direction_valid = (validity.expand_as(target_speed) > 0.5) & (
            target_speed >= wind_direction_min_speed
        )
        prediction_angle = torch.atan2(prediction[:, 1:2], prediction[:, 0:1])
        target_angle = torch.atan2(target[:, 1:2], target[:, 0:1])
        direction_error = (
            torch.remainder(prediction_angle - target_angle + math.pi, 2.0 * math.pi) - math.pi
        )
        self.wind_direction_absolute_error += float(
            (direction_error.abs() * direction_valid).sum().item()
        )
        self.wind_direction_squared_error += float(
            (direction_error.square() * direction_valid).sum().item()
        )
        self.wind_direction_count += int(direction_valid.sum().item())

    def add_ensemble(
        self, members: Tensor, target: Tensor, validity: Tensor, prediction: Tensor
    ) -> None:
        member_count = members.shape[0]
        valid = validity.expand_as(target)
        point_crps = (members - target.unsqueeze(0)).abs().mean(dim=0)
        sorted_members = members.sort(dim=0).values
        rank = torch.arange(member_count, device=members.device, dtype=members.dtype).view(
            member_count, 1, 1, 1, 1
        )
        pairwise_sum = (sorted_members * (2.0 * rank - member_count + 1.0)).sum(dim=0)
        point_crps = point_crps - pairwise_sum / (member_count * (member_count - 1.0))
        crps_count = int(valid.sum().item())
        self.fair_crps += float((point_crps * valid).sum().item())
        self.fair_crps_count += crps_count

        ensemble_variance = members.var(dim=0, unbiased=False).sum(dim=1, keepdim=True)
        point_spread = torch.sqrt(ensemble_variance.clamp_min(0.0))
        point_skill = torch.linalg.vector_norm(prediction - target, dim=1, keepdim=True)
        valid_skill = validity.expand_as(point_skill)
        count = int(valid_skill.sum().item())
        if count == 0:
            return
        spread_values = (
            (point_spread * valid_skill).sum(dim=(1, 2, 3)) / valid_skill.sum(dim=(1, 2, 3))
        ).double()
        skill_values = (
            (point_skill * valid_skill).sum(dim=(1, 2, 3)) / valid_skill.sum(dim=(1, 2, 3))
        ).double()
        self.spread_skill_count += int(spread_values.numel())
        self.spread_sum += float(spread_values.sum().item())
        self.skill_sum += float(skill_values.sum().item())
        self.spread_square_sum += float(spread_values.square().sum().item())
        self.skill_square_sum += float(skill_values.square().sum().item())
        self.spread_skill_product += float((spread_values * skill_values).sum().item())

    def result(self, ensemble: bool) -> dict[str, float | None]:
        if self.count == 0:
            return {}
        result = {
            "vector_rmse": math.sqrt(self.vector_squared_error / self.cell_count),
            "mae": self.absolute_error / self.count,
            "u_bias": self.u_bias / self.cell_count,
            "v_bias": self.v_bias / self.cell_count,
            "wind_speed_rmse": math.sqrt(self.wind_squared_error / self.cell_count),
            "wind_direction_mae_deg": (
                math.degrees(self.wind_direction_absolute_error / self.wind_direction_count)
                if self.wind_direction_count
                else None
            ),
            "wind_direction_rmse_deg": (
                math.degrees(
                    math.sqrt(self.wind_direction_squared_error / self.wind_direction_count)
                )
                if self.wind_direction_count
                else None
            ),
        }
        if ensemble and self.fair_crps_count:
            result["fair_crps"] = self.fair_crps / self.fair_crps_count
            mean_spread = self.spread_sum / self.spread_skill_count
            mean_skill = self.skill_sum / self.spread_skill_count
            result["spread"] = mean_spread
            result["spread_skill"] = mean_spread / mean_skill if mean_skill > 0 else None
            covariance = (
                self.spread_skill_product / self.spread_skill_count - mean_spread * mean_skill
            )
            variance_spread = self.spread_square_sum / self.spread_skill_count - mean_spread**2
            variance_skill = self.skill_square_sum / self.spread_skill_count - mean_skill**2
            spread_second_moment = self.spread_square_sum / self.spread_skill_count
            skill_second_moment = self.skill_square_sum / self.spread_skill_count
            spread_tolerance = 1e-12 * max(abs(spread_second_moment), mean_spread**2)
            skill_tolerance = 1e-12 * max(abs(skill_second_moment), mean_skill**2)
            if math.isclose(variance_spread, 0.0, rel_tol=0.0, abs_tol=spread_tolerance):
                variance_spread = 0.0
            if math.isclose(variance_skill, 0.0, rel_tol=0.0, abs_tol=skill_tolerance):
                variance_skill = 0.0
            denominator = math.sqrt(max(variance_spread * variance_skill, 0.0))
            correlation = covariance / denominator if denominator > 0 else None
            if self.spread_skill_count < 2:
                correlation = None
            result["spread_skill_correlation"] = (
                max(-1.0, min(1.0, correlation)) if correlation is not None else None
            )
        return result


@dataclass(frozen=True)
class _SpeedBinDefinition:
    key: str
    lower_mps: float
    upper_mps: float | None


_SPEED_BIN_DEFINITIONS = (
    _SpeedBinDefinition("speed_0_3", 0.0, 3.0),
    _SpeedBinDefinition("speed_3_5", 3.0, 5.0),
    _SpeedBinDefinition("speed_5_8", 5.0, 8.0),
    _SpeedBinDefinition("speed_8_12", 8.0, 12.0),
    _SpeedBinDefinition("speed_ge_12", 12.0, None),
)
_SPEED_BIN_BOUNDARIES = tuple(
    definition.upper_mps
    for definition in _SPEED_BIN_DEFINITIONS
    if definition.upper_mps is not None
)
_REGION_NAMES = ("all", "land", "sea")


def _new_speed_bin_accumulators() -> dict[str, dict[str, _RegionAccumulator]]:
    return {
        definition.key: {name: _RegionAccumulator() for name in _REGION_NAMES}
        for definition in _SPEED_BIN_DEFINITIONS
    }


def _target_speed_bin_indices(target: Tensor) -> Tensor:
    target_speed = torch.linalg.vector_norm(target, dim=1, keepdim=True)
    boundaries = target.new_tensor(_SPEED_BIN_BOUNDARIES)
    return torch.bucketize(target_speed, boundaries, right=True)


def _accumulate_speed_bins(
    accumulators_by_bin: dict[str, dict[str, _RegionAccumulator]],
    baseline_accumulators_by_bin: dict[str, dict[str, _RegionAccumulator]],
    prediction: Tensor,
    target: Tensor,
    baseline: Tensor,
    region_validities: dict[str, Tensor],
    wind_direction_min_speed: float,
) -> None:
    speed_bin_indices = _target_speed_bin_indices(target)
    for bin_index, definition in enumerate(_SPEED_BIN_DEFINITIONS):
        target_mask = speed_bin_indices == bin_index
        for name, region_validity in region_validities.items():
            bin_validity = region_validity * target_mask
            accumulators_by_bin[definition.key][name].add_deterministic(
                prediction,
                target,
                bin_validity,
                wind_direction_min_speed,
            )
            baseline_accumulators_by_bin[definition.key][name].add_deterministic(
                baseline,
                target,
                bin_validity,
                wind_direction_min_speed,
            )


def _safe_ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _build_speed_bins_payload(
    accumulators_by_bin: dict[str, dict[str, _RegionAccumulator]],
    baseline_accumulators_by_bin: dict[str, dict[str, _RegionAccumulator]],
    region_accumulators: dict[str, _RegionAccumulator],
    baseline_region_accumulators: dict[str, _RegionAccumulator],
) -> dict[str, dict[str, Any]]:
    payload: dict[str, dict[str, Any]] = {}
    for definition in _SPEED_BIN_DEFINITIONS:
        bin_accumulators = accumulators_by_bin[definition.key]
        bin_baseline_accumulators = baseline_accumulators_by_bin[definition.key]
        payload[definition.key] = {
            "lower_mps": definition.lower_mps,
            "upper_mps": definition.upper_mps,
            "cell_counts": {name: bin_accumulators[name].cell_count for name in _REGION_NAMES},
            "cell_fractions": {
                name: _safe_ratio(
                    bin_accumulators[name].cell_count,
                    region_accumulators[name].cell_count,
                )
                for name in _REGION_NAMES
            },
            "vector_squared_error_shares": {
                name: _safe_ratio(
                    bin_accumulators[name].vector_squared_error,
                    region_accumulators[name].vector_squared_error,
                )
                for name in _REGION_NAMES
            },
            "baseline_vector_squared_error_shares": {
                name: _safe_ratio(
                    bin_baseline_accumulators[name].vector_squared_error,
                    baseline_region_accumulators[name].vector_squared_error,
                )
                for name in _REGION_NAMES
            },
            "metrics": {
                name: bin_accumulators[name].result(ensemble=False) for name in _REGION_NAMES
            },
            "baseline_metrics": {
                name: bin_baseline_accumulators[name].result(ensemble=False)
                for name in _REGION_NAMES
            },
        }
    return payload


_DIFFUSION_INFERENCE_KEYS = (
    "sampler_steps",
    "ensemble_members",
    "member_chunk_size",
    "seed",
    "sigma_min",
    "sigma_max",
    "rho",
    "inference_batch_size",
)


def _diffusion_inference_values(
    config: ProjectConfig, overrides: Mapping[str, float | int] | None = None
) -> dict[str, float | int]:
    values: dict[str, float | int] = {
        key: getattr(config.diffusion, key) for key in _DIFFUSION_INFERENCE_KEYS
    }
    if overrides is not None:
        missing = [key for key in _DIFFUSION_INFERENCE_KEYS if key not in overrides]
        if missing:
            raise ValueError(
                "Diffusion inference overrides are missing keys: " + ", ".join(missing)
            )
        values.update({key: overrides[key] for key in _DIFFUSION_INFERENCE_KEYS})
    return values


def _validate_inference_grid(catalog: NetCDFCatalog, inference: WindInference) -> None:
    expected_grid = inference.payload["grid"]
    if list(catalog.shape) != expected_grid["shape"]:
        raise ValueError(
            f"Checkpoint grid shape {expected_grid['shape']} does not match {catalog.shape}."
        )
    if not np.allclose(
        catalog.high_lat, expected_grid["latitude"].numpy(), equal_nan=False
    ) or not np.allclose(catalog.high_lon, expected_grid["longitude"].numpy(), equal_nan=False):
        raise ValueError("Checkpoint coordinates do not match source target coordinates.")


def _new_region_accumulators() -> dict[str, _RegionAccumulator]:
    return {name: _RegionAccumulator() for name in _REGION_NAMES}


def _new_monthly_bucket() -> dict[str, Any]:
    return {
        "samples": 0,
        "accumulators": _new_region_accumulators(),
        "baseline_accumulators": _new_region_accumulators(),
        "speed_bin_accumulators": _new_speed_bin_accumulators(),
        "baseline_speed_bin_accumulators": _new_speed_bin_accumulators(),
    }


def _sample_case_record(
    index: int,
    timestamp: str,
    prediction: np.ndarray,
    baseline: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
) -> dict[str, Any]:
    """Compute the finite per-sample fields used for deterministic case selection."""

    valid = (
        np.isfinite(prediction).all(axis=0)
        & np.isfinite(baseline).all(axis=0)
        & np.isfinite(target).all(axis=0)
    )
    speed = np.linalg.norm(target, axis=0)
    model_squared_error = np.where(valid, np.square(prediction - target).sum(axis=0), 0.0)
    baseline_squared_error = np.where(valid, np.square(baseline - target).sum(axis=0), 0.0)
    sea_high = valid & (mask <= 0.5) & (speed >= 12.0)
    sea_high_count = int(sea_high.sum())
    return {
        "index": index,
        "timestamp": timestamp,
        "model_rmse": (
            float(np.sqrt(model_squared_error[valid].mean())) if valid.any() else math.nan
        ),
        "baseline_rmse": (
            float(np.sqrt(baseline_squared_error[valid].mean())) if valid.any() else math.nan
        ),
        "sea_high_wind_cells": sea_high_count,
        "sea_high_wind_rmse": (
            float(np.sqrt(model_squared_error[sea_high].mean())) if sea_high_count else None
        ),
    }


def _evaluate_dataset(
    config: ProjectConfig,
    *,
    stage: Stage,
    split: str,
    checkpoint_path: Path,
    device: torch.device,
    inference: WindInference,
    dataset: UVDownscalerDataset,
    loader_batch_size: int,
    collect_sample_records: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    loader = DataLoader(
        dataset,
        batch_size=loader_batch_size,
        shuffle=False,
        num_workers=0,
    )
    accumulators = _new_region_accumulators()
    baseline_accumulators = _new_region_accumulators()
    speed_bin_accumulators = _new_speed_bin_accumulators()
    baseline_speed_bin_accumulators = _new_speed_bin_accumulators()
    monthly: dict[str, dict[str, Any]] = {}
    sample_records: list[dict[str, Any]] = []
    offset = 0
    try:
        for batch_index, batch in enumerate(loader):
            moved = {key: value.to(device) for key, value in batch.items()}
            mask = moved["mask"]
            batch_size = moved["raw_target"].shape[0]
            batch_times = list(dataset.times[offset : offset + batch_size])
            batch_months = [str(np.datetime_as_string(time, unit="M")) for time in batch_times]
            if stage == "deterministic":
                prediction = inference.deterministic_batch(moved)
                members = None
            else:
                members, prediction = inference.diffusion_ensemble(
                    moved, seed=diffusion_batch_seed(inference.seed, batch_index)
                )
            region_validities = {
                "all": torch.ones_like(mask),
                "land": mask,
                "sea": 1.0 - mask,
            }
            for name, validity in region_validities.items():
                accumulators[name].add_deterministic(
                    prediction,
                    moved["raw_target"],
                    validity,
                    config.evaluation.wind_direction_min_speed,
                )
                if members is not None:
                    accumulators[name].add_ensemble(
                        members, moved["raw_target"], validity, prediction
                    )
                baseline_accumulators[name].add_deterministic(
                    moved["raw_baseline"],
                    moved["raw_target"],
                    validity,
                    config.evaluation.wind_direction_min_speed,
                )
            _accumulate_speed_bins(
                speed_bin_accumulators,
                baseline_speed_bin_accumulators,
                prediction,
                moved["raw_target"],
                moved["raw_baseline"],
                region_validities,
                config.evaluation.wind_direction_min_speed,
            )
            if collect_sample_records:
                prediction_values = prediction.detach().cpu().numpy()
                target_values = moved["raw_target"].detach().cpu().numpy()
                baseline_values = moved["raw_baseline"].detach().cpu().numpy()
                mask_values = mask.detach().cpu().numpy()[:, 0]
                for local_index in range(batch_size):
                    sample_records.append(
                        _sample_case_record(
                            offset + local_index,
                            str(np.datetime_as_string(batch_times[local_index], unit="s")),
                            prediction_values[local_index],
                            baseline_values[local_index],
                            target_values[local_index],
                            mask_values[local_index],
                        )
                    )
            for month in dict.fromkeys(batch_months):
                local_indices = [
                    index for index, value in enumerate(batch_months) if value == month
                ]
                index_tensor = torch.tensor(local_indices, device=device, dtype=torch.long)
                selected_prediction = prediction.index_select(0, index_tensor)
                selected_target = moved["raw_target"].index_select(0, index_tensor)
                selected_baseline = moved["raw_baseline"].index_select(0, index_tensor)
                selected_members = (
                    members.index_select(1, index_tensor) if members is not None else None
                )
                monthly_batch = monthly.setdefault(month, _new_monthly_bucket())
                monthly_batch["samples"] += len(local_indices)
                selected_region_validities = {
                    name: validity.index_select(0, index_tensor)
                    for name, validity in region_validities.items()
                }
                for name in region_validities:
                    selected_validity = selected_region_validities[name]
                    monthly_batch["accumulators"][name].add_deterministic(
                        selected_prediction,
                        selected_target,
                        selected_validity,
                        config.evaluation.wind_direction_min_speed,
                    )
                    monthly_batch["baseline_accumulators"][name].add_deterministic(
                        selected_baseline,
                        selected_target,
                        selected_validity,
                        config.evaluation.wind_direction_min_speed,
                    )
                    if selected_members is not None:
                        monthly_batch["accumulators"][name].add_ensemble(
                            selected_members,
                            selected_target,
                            selected_validity,
                            selected_prediction,
                        )
                _accumulate_speed_bins(
                    monthly_batch["speed_bin_accumulators"],
                    monthly_batch["baseline_speed_bin_accumulators"],
                    selected_prediction,
                    selected_target,
                    selected_baseline,
                    selected_region_validities,
                    config.evaluation.wind_direction_min_speed,
                )
            offset += batch_size
    finally:
        close_worker_files(dataset)
    result = {
        "stage": stage,
        "split": split,
        "checkpoint": str(checkpoint_path),
        "samples": len(dataset),
        "ensemble_members": inference.members if stage == "diffusion" else 1,
        "metrics": {
            name: accumulator.result(ensemble=stage == "diffusion")
            for name, accumulator in accumulators.items()
        },
        "baseline_metrics": {
            name: accumulator.result(ensemble=False)
            for name, accumulator in baseline_accumulators.items()
        },
        "speed_bins": _build_speed_bins_payload(
            speed_bin_accumulators,
            baseline_speed_bin_accumulators,
            accumulators,
            baseline_accumulators,
        ),
        "monthly": {
            month: {
                "samples": values["samples"],
                "metrics": {
                    name: accumulator.result(ensemble=stage == "diffusion")
                    for name, accumulator in values["accumulators"].items()
                },
                "baseline_metrics": {
                    name: accumulator.result(ensemble=False)
                    for name, accumulator in values["baseline_accumulators"].items()
                },
                "speed_bins": _build_speed_bins_payload(
                    values["speed_bin_accumulators"],
                    values["baseline_speed_bin_accumulators"],
                    values["accumulators"],
                    values["baseline_accumulators"],
                ),
            }
            for month, values in monthly.items()
        },
    }
    return result, sample_records


def _evaluate_selected(
    config: ProjectConfig,
    *,
    stage: Stage,
    checkpoint: str,
    split: str,
    device_request: str,
    limit: int | None,
    start: str | np.datetime64 | None,
    end: str | np.datetime64 | None,
    diffusion_values: Mapping[str, float | int] | None,
    collect_sample_records: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if (start is None) != (end is None):
        raise ValueError("start and end must both be provided for period evaluation.")
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive when provided.")
    if collect_sample_records and stage != "deterministic":
        raise ValueError(
            "Per-sample case selection records are only available for deterministic evaluation."
        )

    device = resolve_device(device_request)
    checkpoint_path = Path(checkpoint).expanduser().resolve()
    catalog = NetCDFCatalog(config)
    values = _diffusion_inference_values(config, diffusion_values)
    inference = WindInference(stage, str(checkpoint_path), device, values, config)
    _validate_inference_grid(catalog, inference)
    is_period = start is not None
    period: dict[str, Any] | None = None
    if start is not None and end is not None:
        start_time = parse_time_bound(start, label="start")
        end_time = parse_time_bound(end, label="end")
        dataset = UVDownscalerDataset(
            catalog,
            split,
            inference.statistics,
            times=catalog.times_between(start_time, end_time),
        )
        period = {
            "start": str(np.datetime_as_string(start_time, unit="s")),
            "end": str(np.datetime_as_string(end_time, unit="s")),
            "end_exclusive": True,
        }
    else:
        dataset = UVDownscalerDataset(catalog, split, inference.statistics)
    if limit is not None:
        dataset.times = dataset.times[:limit]
    if not dataset.times:
        raise ValueError("No target times remain after filtering.")
    if config.data.cache_high_res and (is_period or split == "test"):
        catalog.ensure_high_res_cached(dataset.times)
        catalog.log_high_res_cache_summary()
    if stage == "diffusion" and diffusion_values is not None:
        loader_batch_size = int(values["inference_batch_size"])
    else:
        loader_batch_size = inference_loader_batch_size(config, stage)
    result, sample_records = _evaluate_dataset(
        config,
        stage=stage,
        split=split,
        checkpoint_path=checkpoint_path,
        device=device,
        inference=inference,
        dataset=dataset,
        loader_batch_size=loader_batch_size,
        collect_sample_records=collect_sample_records,
    )
    if period is not None:
        result["period"] = period
    return result, sample_records


def evaluate_split(
    config: ProjectConfig,
    *,
    stage: Stage,
    checkpoint: str,
    split: str,
    device_request: str = "auto",
    limit: int | None = None,
) -> dict[str, Any]:
    """Evaluate one split and return all/land/sea metrics."""

    result, _ = _evaluate_selected(
        config,
        stage=stage,
        checkpoint=checkpoint,
        split=split,
        device_request=device_request,
        limit=limit,
        start=None,
        end=None,
        diffusion_values=None,
        collect_sample_records=False,
    )
    return result


def evaluate_period(
    config: ProjectConfig,
    *,
    stage: Stage,
    checkpoint: str,
    start: str | np.datetime64,
    end: str | np.datetime64,
    device_request: str = "auto",
    limit: int | None = None,
    diffusion_values: Mapping[str, float | int] | None = None,
) -> dict[str, Any]:
    """Evaluate complete target samples in the half-open interval ``[start, end)``."""

    result, _ = _evaluate_selected(
        config,
        stage=stage,
        checkpoint=checkpoint,
        split="period",
        device_request=device_request,
        limit=limit,
        start=start,
        end=end,
        diffusion_values=diffusion_values,
        collect_sample_records=False,
    )
    return result


def evaluate_period_with_sample_records(
    config: ProjectConfig,
    *,
    checkpoint: str,
    start: str | np.datetime64,
    end: str | np.datetime64,
    device_request: str = "auto",
    limit: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate D1 over a period and also return per-sample case-selection records."""

    return _evaluate_selected(
        config,
        stage="deterministic",
        checkpoint=checkpoint,
        split="period",
        device_request=device_request,
        limit=limit,
        start=start,
        end=end,
        diffusion_values=None,
        collect_sample_records=True,
    )


def write_metrics(result: dict[str, Any], path: str | Path) -> None:
    """Write evaluation metrics as readable JSON."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(render_metrics(result) + "\n", encoding="utf-8")


def render_metrics(result: dict[str, Any]) -> str:
    """Serialize metrics with a relocatable checkpoint provenance path."""

    portable_result = dict(result)
    checkpoint = portable_result.get("checkpoint")
    if isinstance(checkpoint, str) and Path(checkpoint).is_absolute():
        portable_result["checkpoint"] = artifact_path(checkpoint)
    return json.dumps(portable_result, indent=2, ensure_ascii=False)
