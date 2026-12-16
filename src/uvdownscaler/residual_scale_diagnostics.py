"""Diagnostics for scale-plus-perpendicular wind residual corrections."""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from uvdownscaler.config import ProjectConfig
from uvdownscaler.data import (
    NetCDFCatalog,
    TrainingStatistics,
    UVDownscalerDataset,
    close_worker_files,
)
from uvdownscaler.inference import WindInference, inference_loader_batch_size, resolve_device
from uvdownscaler.portable_paths import PORTABLE_DATA_ROOT, artifact_path

REGION_NAMES = ("all", "land", "sea")
COORDINATE_SPACE_NAMES = ("target_normalized", "physical")
COORDINATE_SPACE_CHOICES = (*COORDINATE_SPACE_NAMES, "both")
_SCALE_HISTOGRAM_WIDTH = 0.01


@dataclass(frozen=True, slots=True)
class PointwiseScaleFit:
    """Elementwise decomposition of a target correction along a direction field."""

    count: int
    zero_direction_count: int
    baseline_sse: float
    parallel_sse: float
    perpendicular_sse: float
    scales: np.ndarray


@dataclass(frozen=True, slots=True)
class ScalarScaleFit:
    """Least-squares scalar scale and its residual energy for one selection."""

    scale: float
    residual_sse: float
    denominator: float
    zero_direction_count: int


@dataclass(frozen=True, slots=True)
class ProjectionFit:
    """Energy decomposition of vectors into parallel and perpendicular parts."""

    zero_direction_count: int
    total_sse: float
    parallel_sse: float
    perpendicular_sse: float


@dataclass(slots=True)
class _ScaleHistogram:
    """Bounded-memory scale quantiles for large pointwise selections."""

    counts: dict[int, int] = field(default_factory=dict)
    minimum: float = math.inf
    maximum: float = -math.inf
    count: int = 0

    def add(self, values: np.ndarray) -> None:
        if values.size == 0:
            return
        flattened = np.asarray(values, dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(flattened)):
            raise ValueError("Scale values must all be finite.")
        indices, counts = np.unique(
            np.floor(flattened / _SCALE_HISTOGRAM_WIDTH).astype(np.int64),
            return_counts=True,
        )
        for index, count in zip(indices.tolist(), counts.tolist(), strict=True):
            self.counts[index] = self.counts.get(index, 0) + int(count)
        self.minimum = min(self.minimum, float(flattened.min()))
        self.maximum = max(self.maximum, float(flattened.max()))
        self.count += int(flattened.size)

    def quantile(self, probability: float) -> float | None:
        if not 0.0 <= probability <= 1.0:
            raise ValueError("Quantile probability must be in [0, 1].")
        if self.count == 0:
            return None
        rank = probability * (self.count - 1)
        cumulative = 0
        for index in sorted(self.counts):
            cumulative += self.counts[index]
            if cumulative > rank:
                return (index + 0.5) * _SCALE_HISTOGRAM_WIDTH
        return self.maximum

    def summary(self) -> dict[str, float | int | None]:
        return {
            "count": self.count,
            "minimum": self.minimum if self.count else None,
            "p5": self.quantile(0.05),
            "p50": self.quantile(0.50),
            "p95": self.quantile(0.95),
            "maximum": self.maximum if self.count else None,
        }


@dataclass(slots=True)
class _RegionAccumulator:
    """Streaming sufficient statistics for one month and region."""

    month: str
    region: str
    coordinate_space: str = "physical"
    samples_with_extreme_cells: int = 0
    count: int = 0
    zero_direction_count: int = 0
    baseline_sse: float = 0.0
    pointwise_parallel_sse: float = 0.0
    pointwise_perpendicular_sse: float = 0.0
    target_sse: float = 0.0
    global_xx: float = 0.0
    global_xy: float = 0.0
    sample_scale_residual_sse: float = 0.0
    prediction_vector_sse: float = 0.0
    prediction_speed_sse: float = 0.0
    prediction_absolute_total: float = 0.0
    prediction_error_zero_direction_count: int = 0
    prediction_error_parallel_sse: float = 0.0
    prediction_error_perpendicular_sse: float = 0.0
    pointwise_scales: _ScaleHistogram = field(default_factory=_ScaleHistogram)
    sample_scales: _ScaleHistogram = field(default_factory=_ScaleHistogram)

    def add(
        self,
        baseline: np.ndarray,
        target: np.ndarray,
        prediction: np.ndarray,
        validity: np.ndarray,
        *,
        epsilon: float,
    ) -> None:
        validity = _as_boolean_validity(validity, expected_count=baseline.shape[0])
        selected_baseline = baseline[validity]
        if selected_baseline.size == 0:
            return
        selected_target = target[validity]
        selected_prediction = prediction[validity]
        pointwise = decompose_pointwise_scale(selected_baseline, selected_target, epsilon=epsilon)
        sample_fit = fit_scalar_scale(selected_baseline, selected_target, epsilon=epsilon)
        prediction_error = decompose_vector_projection(
            selected_prediction - selected_target,
            selected_baseline,
            epsilon=epsilon,
        )

        self.samples_with_extreme_cells += 1
        self.count += pointwise.count
        self.zero_direction_count += pointwise.zero_direction_count
        self.baseline_sse += pointwise.baseline_sse
        self.pointwise_parallel_sse += pointwise.parallel_sse
        self.pointwise_perpendicular_sse += pointwise.perpendicular_sse
        self.pointwise_scales.add(pointwise.scales)
        self.target_sse += float(np.square(selected_target, dtype=np.float64).sum())
        self.global_xx += float(np.square(selected_baseline, dtype=np.float64).sum())
        self.global_xy += float((selected_baseline * selected_target).sum(dtype=np.float64))
        self.sample_scale_residual_sse += sample_fit.residual_sse
        if sample_fit.denominator > epsilon:
            self.sample_scales.add(np.asarray([sample_fit.scale], dtype=np.float64))

        prediction_error_vector = selected_prediction - selected_target
        self.prediction_vector_sse += float(
            np.square(prediction_error_vector, dtype=np.float64).sum()
        )
        prediction_speed = np.linalg.norm(selected_prediction, axis=1)
        target_speed = np.linalg.norm(selected_target, axis=1)
        self.prediction_speed_sse += float(
            np.square(prediction_speed - target_speed, dtype=np.float64).sum()
        )
        self.prediction_absolute_total += float(
            np.linalg.norm(prediction_error_vector, axis=1).sum(dtype=np.float64)
        )
        self.prediction_error_zero_direction_count += prediction_error.zero_direction_count
        self.prediction_error_parallel_sse += prediction_error.parallel_sse
        self.prediction_error_perpendicular_sse += prediction_error.perpendicular_sse

    def result(self) -> dict[str, Any]:
        baseline_rmse = _rmse(self.baseline_sse, self.count)
        pointwise = _scale_result(
            count=self.count,
            zero_direction_count=self.zero_direction_count,
            baseline_sse=self.baseline_sse,
            residual_sse=self.pointwise_perpendicular_sse,
            scales=self.pointwise_scales.summary(),
        )
        sample_region = _scale_result(
            count=self.count,
            zero_direction_count=self.zero_direction_count,
            baseline_sse=self.baseline_sse,
            residual_sse=self.sample_scale_residual_sse,
            scales=self.sample_scales.summary(),
        )
        if self.global_xx > 0:
            global_scale = self.global_xy / self.global_xx
            global_residual_sse = max(
                self.target_sse
                - 2.0 * global_scale * self.global_xy
                + global_scale * global_scale * self.global_xx,
                0.0,
            )
            global_scales: dict[str, Any] = {
                "count": 1,
                "scale": global_scale,
                "minimum": global_scale,
                "p5": None,
                "p50": global_scale,
                "p95": None,
                "maximum": global_scale,
            }
        else:
            global_residual_sse = self.baseline_sse
            global_scales = {
                "count": 0,
                "scale": None,
                "minimum": None,
                "p5": None,
                "p50": None,
                "p95": None,
                "maximum": None,
            }
        month_region = _scale_result(
            count=self.count,
            zero_direction_count=self.zero_direction_count,
            baseline_sse=self.baseline_sse,
            residual_sse=global_residual_sse,
            scales=global_scales,
        )
        prediction_projection_total = (
            self.prediction_error_parallel_sse + self.prediction_error_perpendicular_sse
        )
        return {
            "month": self.month,
            "region": self.region,
            "samples_with_extreme_cells": self.samples_with_extreme_cells,
            "extreme_cell_count": self.count,
            "zero_baseline_direction_cells": self.zero_direction_count,
            "baseline_error": {
                "sse": self.baseline_sse,
                "rmse": baseline_rmse,
            },
            "pointwise_scale": pointwise,
            "sample_region_scale": sample_region,
            "month_region_global_scale": month_region,
            "current_prediction": {
                "vector_rmse": _rmse(self.prediction_vector_sse, self.count),
                "wind_speed_rmse": (
                    _rmse(self.prediction_speed_sse, self.count)
                    if self.coordinate_space == "physical"
                    else None
                ),
                "normalized_vector_norm_rmse": (
                    _rmse(self.prediction_speed_sse, self.count)
                    if self.coordinate_space == "target_normalized"
                    else None
                ),
                "mae": (self.prediction_absolute_total / self.count if self.count else None),
                "error_projection_on_baseline": {
                    "zero_direction_cells": self.prediction_error_zero_direction_count,
                    "parallel_sse": self.prediction_error_parallel_sse,
                    "perpendicular_sse": self.prediction_error_perpendicular_sse,
                    "parallel_sse_share": _share(
                        self.prediction_error_parallel_sse, prediction_projection_total
                    ),
                    "perpendicular_sse_share": _share(
                        self.prediction_error_perpendicular_sse, prediction_projection_total
                    ),
                },
            },
        }


def select_times(
    times: Sequence[np.datetime64],
    *,
    months: Iterable[int],
    start: str | None = None,
    end: str | None = None,
) -> list[np.datetime64]:
    """Filter target times by calendar month and optional inclusive dates."""

    selected_months = {int(month) for month in months}
    if not selected_months or any(month < 1 or month > 12 for month in selected_months):
        raise ValueError("months must contain one or more values in [1, 12].")
    start_time = np.datetime64(start, "D") if start is not None else None
    end_time = np.datetime64(end, "D") if end is not None else None
    if start_time is not None and end_time is not None and start_time > end_time:
        raise ValueError("start must not be later than end.")
    selected: list[np.datetime64] = []
    for timestamp in times:
        value = np.datetime64(timestamp)
        value_date = value.astype("datetime64[D]")
        if int(str(value)[5:7]) not in selected_months:
            continue
        if start_time is not None and value_date < start_time:
            continue
        if end_time is not None and value_date > end_time:
            continue
        selected.append(timestamp)
    if not selected:
        raise ValueError("No target times remain after month/start/end filtering.")
    return selected


def decompose_pointwise_scale(
    baseline: np.ndarray,
    target: np.ndarray,
    *,
    epsilon: float,
) -> PointwiseScaleFit:
    """Decompose target-minus-baseline along and perpendicular to each baseline vector."""

    x, y = _validated_vector_pairs(baseline, target)
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive.")
    correction = y - x
    squared_length = np.square(x, dtype=np.float64).sum(axis=1)
    nonzero = squared_length > epsilon
    coefficient = np.zeros(x.shape[0], dtype=np.float64)
    coefficient[nonzero] = (correction[nonzero] * x[nonzero]).sum(
        axis=1, dtype=np.float64
    ) / squared_length[nonzero]
    parallel = coefficient[:, None] * x
    perpendicular = correction - parallel
    return PointwiseScaleFit(
        count=int(x.shape[0]),
        zero_direction_count=int(np.count_nonzero(~nonzero)),
        baseline_sse=float(np.square(correction, dtype=np.float64).sum()),
        parallel_sse=float(np.square(parallel, dtype=np.float64).sum()),
        perpendicular_sse=float(np.square(perpendicular, dtype=np.float64).sum()),
        scales=1.0 + coefficient[nonzero],
    )


def fit_scalar_scale(
    baseline: np.ndarray,
    target: np.ndarray,
    *,
    epsilon: float,
) -> ScalarScaleFit:
    """Fit one least-squares scale for a collection of baseline/target vectors."""

    x, y = _validated_vector_pairs(baseline, target)
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive.")
    denominator = float(np.square(x, dtype=np.float64).sum())
    zero_direction_count = int(np.count_nonzero(np.square(x).sum(axis=1) <= epsilon))
    if denominator <= epsilon:
        scale = 1.0
        residual = y - x
    else:
        scale = float((x * y).sum(dtype=np.float64) / denominator)
        residual = y - scale * x
    return ScalarScaleFit(
        scale=scale,
        residual_sse=float(np.square(residual, dtype=np.float64).sum()),
        denominator=denominator,
        zero_direction_count=zero_direction_count,
    )


def decompose_vector_projection(
    vectors: np.ndarray,
    directions: np.ndarray,
    *,
    epsilon: float,
) -> ProjectionFit:
    """Split vectors into components parallel and perpendicular to each direction."""

    x, y = _validated_vector_pairs(directions, vectors)
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive.")
    squared_length = np.square(x, dtype=np.float64).sum(axis=1)
    nonzero = squared_length > epsilon
    coefficient = np.zeros(x.shape[0], dtype=np.float64)
    coefficient[nonzero] = (y[nonzero] * x[nonzero]).sum(axis=1, dtype=np.float64) / squared_length[
        nonzero
    ]
    parallel = coefficient[:, None] * x
    perpendicular = y - parallel
    return ProjectionFit(
        zero_direction_count=int(np.count_nonzero(~nonzero)),
        total_sse=float(np.square(y, dtype=np.float64).sum()),
        parallel_sse=float(np.square(parallel, dtype=np.float64).sum()),
        perpendicular_sse=float(np.square(perpendicular, dtype=np.float64).sum()),
    )


def analyze_residual_scale_decomposition(
    config: ProjectConfig,
    *,
    checkpoint: str | Path,
    output_dir: str | Path,
    months: Iterable[int] = (7, 9),
    start: str | None = None,
    end: str | None = None,
    threshold_mps: float = 12.0,
    epsilon: float = 1.0e-8,
    batch_size: int | None = None,
    limit: int | None = None,
    device_request: str = "cuda",
    coordinate_space: str = "target_normalized",
) -> dict[str, Path]:
    """Evaluate scale/residual decompositions on extreme-wind test grids."""

    if not math.isfinite(threshold_mps) or threshold_mps < 0:
        raise ValueError("threshold_mps must be finite and non-negative.")
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive when provided.")
    selected_spaces = _resolve_coordinate_spaces(coordinate_space)
    device = resolve_device(device_request)
    checkpoint_path = Path(checkpoint).expanduser().resolve()
    inference = WindInference(
        "deterministic",
        str(checkpoint_path),
        device,
        {
            "sampler_steps": config.diffusion.sampler_steps,
            "ensemble_members": config.diffusion.ensemble_members,
            "member_chunk_size": config.diffusion.member_chunk_size,
            "seed": config.diffusion.seed,
            "sigma_min": config.diffusion.sigma_min,
            "sigma_max": config.diffusion.sigma_max,
            "rho": config.diffusion.rho,
        },
        config,
    )
    if hasattr(inference, "feature_set"):
        config.data.static_feature_set = inference.feature_set
    catalog = NetCDFCatalog(config)
    expected_grid = inference.payload["grid"]
    if list(catalog.shape) != expected_grid["shape"]:
        raise ValueError(
            f"Checkpoint grid {expected_grid['shape']} does not match data grid {catalog.shape}."
        )
    if not np.allclose(catalog.high_lat, expected_grid["latitude"].numpy(), equal_nan=False):
        raise ValueError("Checkpoint latitude coordinates do not match target coordinates.")
    if not np.allclose(catalog.high_lon, expected_grid["longitude"].numpy(), equal_nan=False):
        raise ValueError("Checkpoint longitude coordinates do not match target coordinates.")

    dataset = UVDownscalerDataset(catalog, "test", inference.statistics)
    selected_times = select_times(dataset.times, months=months, start=start, end=end)
    if limit is not None:
        selected_times = selected_times[:limit]
    dataset.times = selected_times
    if config.data.cache_high_res:
        catalog.ensure_high_res_cached(selected_times)
        catalog.log_high_res_cache_summary()
    loader = DataLoader(
        dataset,
        batch_size=(
            inference_loader_batch_size(config, "deterministic")
            if batch_size is None
            else batch_size
        ),
        shuffle=False,
        num_workers=0,
    )

    selected_month_labels = sorted({str(time)[:7] for time in selected_times})
    month_counts = {
        month: sum(str(time).startswith(month) for time in selected_times)
        for month in selected_month_labels
    }
    accumulators = {
        (space, month, region): _RegionAccumulator(
            month=month, region=region, coordinate_space=space
        )
        for space in selected_spaces
        for month in selected_month_labels
        for region in REGION_NAMES
    }
    sample_offset = 0
    try:
        with torch.no_grad():
            for batch in loader:
                prediction = inference.deterministic_batch(batch)
                target = batch["raw_target"].to(device)
                baseline = batch["raw_baseline"].to(device)
                mask = batch["mask"].to(device)
                target_speed = torch.linalg.vector_norm(target, dim=1)
                extreme = target_speed >= threshold_mps
                land_masks, extreme_masks = _cpu_boolean_batch_fields(mask, extreme)
                space_fields = {
                    "physical": (baseline, target, prediction),
                }
                if "target_normalized" in selected_spaces:
                    space_fields["target_normalized"] = (
                        _normalize_target_wind(baseline, inference.statistics),
                        _normalize_target_wind(target, inference.statistics),
                        _normalize_target_wind(prediction, inference.statistics),
                    )
                for sample_index in range(target.shape[0]):
                    time_index = sample_offset + sample_index
                    month = str(selected_times[time_index])[:7]
                    sample_land = land_masks[sample_index]
                    sample_extreme = extreme_masks[sample_index]
                    region_validity = {
                        "all": sample_extreme,
                        "land": sample_extreme & sample_land,
                        "sea": sample_extreme & ~sample_land,
                    }
                    for space in selected_spaces:
                        space_baseline, space_target, space_prediction = space_fields[space]
                        x = _flatten_vector_field(space_baseline[sample_index])
                        y = _flatten_vector_field(space_target[sample_index])
                        predicted = _flatten_vector_field(space_prediction[sample_index])
                        for region, validity in region_validity.items():
                            accumulators[(space, month, region)].add(
                                x,
                                y,
                                predicted,
                                validity,
                                epsilon=epsilon,
                            )
                sample_offset += target.shape[0]
                completed = sample_offset
                if completed == len(selected_times) or completed % 100 < prediction.shape[0]:
                    print(
                        f"residual scale decomposition: {completed}/{len(selected_times)} samples",
                        flush=True,
                    )
    finally:
        close_worker_files(dataset)

    payload = {
        "metadata": {
            "split": "test",
            "checkpoint": str(checkpoint_path),
            "data_root": str(catalog.root),
            "selected_samples": len(selected_times),
            "selected_start": str(selected_times[0]),
            "selected_end": str(selected_times[-1]),
            "selected_months": selected_month_labels,
            "month_sample_counts": month_counts,
            "extreme_wind_threshold_mps": threshold_mps,
            "coordinate_space": coordinate_space,
            "zero_direction_epsilon_squared": epsilon,
            "scale_quantile_histogram_width": _SCALE_HISTOGRAM_WIDTH,
            "definitions": {
                "baseline_correction": "d = target - baseline",
                "pointwise_scale": "s=1+(d dot x)/(x dot x), r=d-(s-1)x",
                "scalar_scale": "s=sum(x dot target)/sum(x dot x)",
                "perpendicular_residual": "r dot x = 0 after pointwise projection",
                "target_normalized_coordinates": (
                    "u_norm=(u- target_wind.u_mean)/target_wind.u_std; "
                    "v_norm=(v- target_wind.v_mean)/target_wind.v_std"
                ),
                "target_normalized_metric_units": (
                    "vector_rmse and mae are component errors in normalized coordinate units; "
                    "normalized_vector_norm_rmse is the RMSE of normalized vector norms; "
                    "wind_speed_rmse is null in this space"
                ),
                "normalized_prediction_center": (
                    "s*x+r is centered on the training target-wind means after inverse "
                    "normalization, not on zero physical wind"
                ),
            },
        },
        "coordinate_space_results": {
            space: {
                "monthly": {
                    month: {
                        region: accumulators[(space, month, region)].result()
                        for region in REGION_NAMES
                    }
                    for month in selected_month_labels
                }
            }
            for space in selected_spaces
        },
    }
    return write_residual_scale_diagnostics(payload, output_dir)


def write_residual_scale_diagnostics(
    payload: dict[str, Any], output_dir: str | Path
) -> dict[str, Path]:
    """Write compact JSON and CSV summaries without retaining grid predictions."""

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    json_path = destination / "residual_scale_decomposition.json"
    csv_path = destination / "residual_scale_decomposition.csv"
    portable_payload = dict(payload)
    metadata = dict(payload.get("metadata", {}))
    if metadata.get("checkpoint"):
        metadata["checkpoint"] = artifact_path(metadata["checkpoint"])
    if metadata.get("data_root"):
        metadata["data_root"] = PORTABLE_DATA_ROOT.as_posix()
    portable_payload["metadata"] = metadata
    json_path.write_text(
        json.dumps(portable_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "coordinate_space",
                "month",
                "region",
                "method",
                "count",
                "baseline_sse",
                "baseline_rmse",
                "corrected_sse",
                "corrected_rmse",
                "scale_explained_sse_share",
                "residual_required_sse_share",
                "scale_p5",
                "scale_p50",
                "scale_p95",
                "zero_direction_cells",
            ),
        )
        writer.writeheader()
        for coordinate_space, space_result in payload["coordinate_space_results"].items():
            for month, regions in space_result["monthly"].items():
                for region, result in regions.items():
                    baseline = result["baseline_error"]
                    for method in (
                        "pointwise_scale",
                        "sample_region_scale",
                        "month_region_global_scale",
                    ):
                        scale_result = result[method]
                        writer.writerow(
                            {
                                "coordinate_space": coordinate_space,
                                "month": month,
                                "region": region,
                                "method": method,
                                "count": result["extreme_cell_count"],
                                "baseline_sse": baseline["sse"],
                                "baseline_rmse": baseline["rmse"],
                                "corrected_sse": scale_result["corrected_sse"],
                                "corrected_rmse": scale_result["corrected_rmse"],
                                "scale_explained_sse_share": scale_result[
                                    "scale_explained_sse_share"
                                ],
                                "residual_required_sse_share": scale_result[
                                    "residual_required_sse_share"
                                ],
                                "scale_p5": scale_result["scales"]["p5"],
                                "scale_p50": scale_result["scales"]["p50"],
                                "scale_p95": scale_result["scales"]["p95"],
                                "zero_direction_cells": result["zero_baseline_direction_cells"],
                            }
                        )
    return {"json": json_path, "csv": csv_path}


def _scale_result(
    *,
    count: int,
    zero_direction_count: int,
    baseline_sse: float,
    residual_sse: float,
    scales: dict[str, Any],
) -> dict[str, Any]:
    corrected_sse = max(residual_sse, 0.0)
    scale_explained_sse = max(baseline_sse - corrected_sse, 0.0)
    return {
        "corrected_sse": corrected_sse,
        "corrected_rmse": _rmse(corrected_sse, count),
        "scale_explained_sse": scale_explained_sse,
        "scale_explained_sse_share": _share(scale_explained_sse, baseline_sse),
        "residual_required_sse_share": _share(corrected_sse, baseline_sse),
        "zero_direction_cells": zero_direction_count,
        "scales": scales,
    }


def _validated_vector_pairs(first: np.ndarray, second: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    left = np.asarray(first, dtype=np.float64)
    right = np.asarray(second, dtype=np.float64)
    if left.ndim != 2 or left.shape[1] != 2 or right.shape != left.shape:
        raise ValueError(
            "Vector selections must both have shape [N,2], received "
            f"{left.shape} and {right.shape}."
        )
    if not np.all(np.isfinite(left)) or not np.all(np.isfinite(right)):
        raise ValueError("Vector selections must contain only finite values.")
    return left, right


def _flatten_vector_field(field: torch.Tensor) -> np.ndarray:
    values = field.detach().cpu().numpy().astype(np.float64, copy=False)
    if values.ndim != 3 or values.shape[0] != 2:
        raise ValueError(f"Wind field must have shape [2,H,W], received {values.shape}.")
    return np.moveaxis(values, 0, -1).reshape(-1, 2)


def _resolve_coordinate_spaces(coordinate_space: str) -> tuple[str, ...]:
    """Resolve one coordinate-space request into the spaces to evaluate."""

    if coordinate_space not in COORDINATE_SPACE_CHOICES:
        choices = ", ".join(COORDINATE_SPACE_CHOICES)
        raise ValueError(f"coordinate_space must be one of: {choices}.")
    if coordinate_space == "both":
        return COORDINATE_SPACE_NAMES
    return (coordinate_space,)


def _normalize_target_wind(field: torch.Tensor, statistics: TrainingStatistics) -> torch.Tensor:
    """Convert one physical [B,2,H,W] wind field to target-normalized coordinates."""

    if field.ndim != 4 or field.shape[1] != 2:
        raise ValueError(f"Wind field must have shape [B,2,H,W], received {tuple(field.shape)}.")
    mean_values = [statistics.target_wind.u_mean, statistics.target_wind.v_mean]
    standard_deviation_values = [statistics.target_wind.u_std, statistics.target_wind.v_std]
    if not all(math.isfinite(value) and value > 0 for value in standard_deviation_values):
        raise ValueError("Target wind standard deviations must be finite and positive.")
    mean = field.new_tensor(mean_values).view(1, 2, 1, 1)
    standard_deviation = field.new_tensor(standard_deviation_values).view(1, 2, 1, 1)
    return (field - mean) / standard_deviation


def _cpu_boolean_batch_fields(
    mask: torch.Tensor, extreme: torch.Tensor
) -> tuple[np.ndarray, np.ndarray]:
    """Transfer land and extreme-wind masks together and return 2-D bool arrays."""

    if mask.ndim != 4 or mask.shape[1] != 1:
        raise ValueError(f"mask must have shape [B,1,H,W], received {tuple(mask.shape)}.")
    expected_extreme_shape = (mask.shape[0], *mask.shape[2:])
    if tuple(extreme.shape) != expected_extreme_shape:
        raise ValueError(
            "extreme must have shape [B,H,W], received "
            f"{tuple(extreme.shape)} instead of {expected_extreme_shape}."
        )
    combined = torch.stack((mask[:, 0] > 0.5, extreme.to(dtype=torch.bool)), dim=1)
    values = combined.detach().cpu().numpy().astype(bool, copy=False)
    return values[:, 0].reshape(mask.shape[0], -1), values[:, 1].reshape(mask.shape[0], -1)


def _as_boolean_validity(validity: np.ndarray, *, expected_count: int) -> np.ndarray:
    """Validate one-dimensional cell selection and normalize it to numpy bool."""

    values = np.asarray(validity)
    if values.shape != (expected_count,):
        raise ValueError(
            "validity must have one entry per vector, received "
            f"{values.shape} for {expected_count} vectors."
        )
    if values.dtype != np.bool_:
        if not np.all((values == 0) | (values == 1)):
            raise ValueError("Non-boolean validity values must be exactly 0 or 1.")
        values = values.astype(bool)
    return values


def _rmse(squared_error: float, count: int) -> float | None:
    return math.sqrt(max(squared_error, 0.0) / count) if count else None


def _share(value: float, denominator: float) -> float | None:
    return value / denominator if denominator > 0 else None
