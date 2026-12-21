"""GDEX-truth evaluation of D1 and the land/sea diffusion ensemble mean."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from uvdownscaler.checkpoint import load_checkpoint_payload
from uvdownscaler.config import ProjectConfig
from uvdownscaler.data import (
    NetCDFCatalog,
    TrainingStatistics,
    UVDownscalerInferenceDataset,
    close_worker_files,
)
from uvdownscaler.errors import (
    CheckpointCompatibilityError,
    DataValidationError,
    MissingDataError,
)
from uvdownscaler.gdex_evaluation import (
    D1CaseRecord,
    ExactTimeAlignment,
    GdexInterpolatedField,
    GdexMetricsAccumulator,
    GdexReferenceSource,
    GdexRegionAccumulator,
    StaticGrid,
    align_exact_times,
    align_static_grid_to_checkpoint,
    case_record_to_dict,
    compare_gdex_paired_metrics,
    interpolate_gdex_reference,
    load_gdex_reference,
    load_static_grid,
    parse_utc_timestamp,
    select_d1_representative_cases,
    static_grid_fingerprint,
    summarize_sample,
    validate_checkpoint_grid,
)
from uvdownscaler.inference import WindInference, diffusion_batch_seed, resolve_device
from uvdownscaler.portable_paths import artifact_path
from uvdownscaler.visualization import _checkpoint_sampling_settings

_REGIONS = ("all", "land", "sea")
_REGION_LABELS = {"all": "全区域", "land": "陆地", "sea": "海洋"}
_REGION_TITLES = {"all": "All cells", "land": "Land", "sea": "Sea"}
_CASE_ORDER = ("typical", "best", "worst", "high_wind")
_CASE_LABELS = {
    "typical": "D1 典型样例",
    "best": "D1 误差最小样例",
    "worst": "D1 误差最大样例",
    "high_wind": "高风 D1 误差最大样例",
}
_CASE_RULES = {
    "typical": "D1 vector RMSE 最接近全体样本中位数",
    "best": "D1 vector RMSE 最小",
    "worst": "D1 vector RMSE 最大",
    "high_wind": "样本平均真值风速位于最高四分位的样本中 D1 vector RMSE 最大",
}
_DIFFUSION_SETTING_KEYS = (
    "sampler_steps",
    "ensemble_members",
    "member_chunk_size",
    "seed",
    "sigma_min",
    "sigma_max",
    "rho",
    "inference_batch_size",
)
_METRIC_LABELS = {
    "vector_rmse": "矢量 RMSE (m/s)",
    "wind_speed_rmse": "风速 RMSE (m/s)",
    "wind_direction_rmse_deg": "风向 RMSE (°)",
}
_PLOT_COLORS = {"deterministic": "#1f77b4", "diffusion": "#d95f02"}
_INVALID_COLOR = "#bdbdbd"


def _resolve_existing_file(path: str | Path, label: str) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise DataValidationError(f"{label} does not exist or is not a file: {resolved}")
    return resolved


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _timestamp_text(value: np.datetime64) -> str:
    normalized = np.datetime64(value, "ns")
    if normalized.astype("datetime64[s]").astype("datetime64[ns]") == normalized:
        return str(normalized.astype("datetime64[s]"))
    return str(normalized)


def _normalized_deterministic_model_config(
    payload: Mapping[str, Any], *, field: str
) -> dict[str, Any]:
    raw = payload.get(field)
    if not isinstance(raw, Mapping):
        raise CheckpointCompatibilityError(f"Checkpoint is missing {field!r}.")
    required = ("base_channels", "depth", "dropout", "time_embedding_dim")
    missing = [key for key in required if key not in raw]
    if missing:
        raise CheckpointCompatibilityError(
            f"Checkpoint {field!r} is missing model fields: {', '.join(missing)}."
        )
    return {
        "base_channels": raw["base_channels"],
        "depth": raw["depth"],
        "dropout": raw["dropout"],
        "time_embedding_dim": raw["time_embedding_dim"],
        "deterministic_head_mode": raw.get("deterministic_head_mode", "residual"),
    }


def _validated_training_statistics(payload: Mapping[str, Any], label: str) -> TrainingStatistics:
    raw = payload.get("training_statistics")
    if not isinstance(raw, Mapping):
        raise CheckpointCompatibilityError(
            f"{label} checkpoint is missing embedded training_statistics."
        )
    try:
        return TrainingStatistics.from_dict(dict(raw))
    except (TypeError, ValueError, DataValidationError) as exc:
        raise CheckpointCompatibilityError(
            f"{label} checkpoint has invalid training_statistics: {exc}"
        ) from exc


def _validate_checkpoint_payloads(
    deterministic_payload: Mapping[str, Any], diffusion_payload: Mapping[str, Any]
) -> dict[str, float | int]:
    """Validate stage, land/sea head, sampling, and embedded D1 weights."""

    if deterministic_payload.get("stage") != "deterministic":
        raise CheckpointCompatibilityError(
            "The explicit D1 checkpoint must contain a deterministic-stage bundle."
        )
    if diffusion_payload.get("stage") != "diffusion":
        raise CheckpointCompatibilityError(
            "The diffusion checkpoint must contain a diffusion-stage bundle."
        )
    if diffusion_payload.get("diffusion_head_mode") != "land_sea":
        raise CheckpointCompatibilityError(
            "The diffusion checkpoint must use diffusion_head_mode='land_sea'; "
            f"received {diffusion_payload.get('diffusion_head_mode')!r}."
        )
    deterministic_config = _normalized_deterministic_model_config(
        deterministic_payload, field="model_config"
    )
    embedded_config = _normalized_deterministic_model_config(
        diffusion_payload, field="deterministic_model_config"
    )
    if deterministic_config != embedded_config:
        raise CheckpointCompatibilityError(
            "Diffusion checkpoint embedded deterministic model configuration differs from D1."
        )

    deterministic_contract = deterministic_payload.get("data_contract")
    diffusion_contract = diffusion_payload.get("data_contract")
    if not isinstance(deterministic_contract, Mapping) or not isinstance(
        diffusion_contract, Mapping
    ):
        raise CheckpointCompatibilityError("Both checkpoints must embed data_contract metadata.")
    if dict(deterministic_contract) != dict(diffusion_contract):
        differing_keys = sorted(
            key
            for key in set(deterministic_contract) | set(diffusion_contract)
            if deterministic_contract.get(key) != diffusion_contract.get(key)
        )
        raise CheckpointCompatibilityError(
            "Deterministic and diffusion checkpoints have different data_contract fields: "
            f"{', '.join(differing_keys)}."
        )

    deterministic_statistics = _validated_training_statistics(
        deterministic_payload, "Deterministic"
    )
    diffusion_statistics = _validated_training_statistics(diffusion_payload, "Diffusion")
    if deterministic_statistics != diffusion_statistics:
        raise CheckpointCompatibilityError(
            "Deterministic and diffusion checkpoints have different training_statistics; "
            "physical D1 outputs from the embedded model would not be interchangeable."
        )

    expected_state = deterministic_payload.get("model_state_dict")
    embedded_state = diffusion_payload.get("deterministic_model_state_dict")
    if not isinstance(expected_state, Mapping) or not isinstance(embedded_state, Mapping):
        raise CheckpointCompatibilityError(
            "Checkpoints do not contain comparable deterministic model state dictionaries."
        )
    if set(expected_state) != set(embedded_state):
        missing = sorted(set(expected_state) - set(embedded_state))
        extra = sorted(set(embedded_state) - set(expected_state))
        raise CheckpointCompatibilityError(
            "Diffusion checkpoint embedded deterministic state keys differ from D1: "
            f"missing={missing}, extra={extra}."
        )
    for key in sorted(expected_state):
        expected = expected_state[key]
        embedded = embedded_state[key]
        if (
            not isinstance(expected, torch.Tensor)
            or not isinstance(embedded, torch.Tensor)
            or expected.shape != embedded.shape
            or expected.dtype != embedded.dtype
            or not torch.equal(expected, embedded)
        ):
            raise CheckpointCompatibilityError(
                f"Diffusion checkpoint embedded deterministic tensor {key!r} differs from D1 "
                "in shape, dtype, or value."
            )
    return _checkpoint_sampling_settings(dict(diffusion_payload))


def _checkpoint_compatibility_summary(
    deterministic_payload: Mapping[str, Any], diffusion_payload: Mapping[str, Any]
) -> dict[str, Any]:
    deterministic_config = _normalized_deterministic_model_config(
        deterministic_payload, field="model_config"
    )
    embedded_config = _normalized_deterministic_model_config(
        diffusion_payload, field="deterministic_model_config"
    )
    deterministic_contract = deterministic_payload["data_contract"]
    return {
        "embedded_deterministic_model_config_matches_d1": deterministic_config == embedded_config,
        "embedded_deterministic_head_mode": deterministic_config["deterministic_head_mode"],
        "embedded_deterministic_state_dict_matches_d1": True,
        "training_statistics_match": True,
        "data_contract_matches": True,
        "normalization_version": deterministic_contract["normalization_version"],
        "terrain_normalization": deterministic_contract["terrain_normalization"],
    }


def _prepare_static_grid(
    mask_file: Path,
    deterministic_payload: Mapping[str, Any],
    diffusion_payload: Mapping[str, Any],
) -> tuple[StaticGrid, StaticGrid, str, str]:
    """Load the explicit mask and align its order to both checkpoint grids."""

    native = load_static_grid(mask_file)
    if not np.all(np.isin(native.land_sea_mask, (0, 1))):
        raise DataValidationError(
            "Model inference requires the explicit static land_sea_mask to contain only "
            "binary values 0 and 1; excluded -1 cells are supported only by scoring."
        )
    deterministic_grid = align_static_grid_to_checkpoint(native, deterministic_payload)
    diffusion_grid = align_static_grid_to_checkpoint(native, diffusion_payload)
    validate_checkpoint_grid(deterministic_payload, deterministic_grid)
    validate_checkpoint_grid(diffusion_payload, diffusion_grid)
    if not np.array_equal(deterministic_grid.latitude, diffusion_grid.latitude) or not (
        np.array_equal(deterministic_grid.longitude, diffusion_grid.longitude)
    ):
        raise CheckpointCompatibilityError(
            "Deterministic and diffusion checkpoints do not define the same output coordinates."
        )
    if not np.array_equal(deterministic_grid.land_sea_mask, diffusion_grid.land_sea_mask):
        raise CheckpointCompatibilityError(
            "Static mask alignment differs between the deterministic and diffusion checkpoints."
        )
    return (
        native,
        deterministic_grid,
        static_grid_fingerprint(native),
        static_grid_fingerprint(deterministic_grid),
    )


def _validate_catalog_grid(
    catalog: NetCDFCatalog, mask_file: Path, aligned_grid: StaticGrid
) -> None:
    if catalog.static_file.resolve() != mask_file.resolve():
        raise DataValidationError(
            "Configured catalog static file does not equal the explicit --mask-file."
        )
    if catalog.shape != (aligned_grid.latitude.size, aligned_grid.longitude.size):
        raise DataValidationError(
            f"Catalog grid shape {catalog.shape} does not match checkpoint/static grid "
            f"{(aligned_grid.latitude.size, aligned_grid.longitude.size)}."
        )
    if not np.allclose(
        catalog.high_lat,
        aligned_grid.latitude,
        rtol=0.0,
        atol=1.0e-5,
        equal_nan=False,
    ) or not np.allclose(
        catalog.high_lon,
        aligned_grid.longitude,
        rtol=0.0,
        atol=1.0e-5,
        equal_nan=False,
    ):
        raise DataValidationError(
            "Catalog output coordinates do not align with the checkpoint/static grid."
        )


def _catalog_time_bound(value: str | np.datetime64 | datetime) -> np.datetime64:
    return parse_utc_timestamp(value).astype("datetime64[s]")


def _validate_limit(limit: int | None) -> None:
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0):
        raise ValueError("--limit must be a positive integer.")


def _exact_time_selection(
    catalog: NetCDFCatalog,
    reference: GdexReferenceSource,
    *,
    start: str | np.datetime64 | datetime,
    end: str | np.datetime64 | datetime,
    limit: int | None,
) -> tuple[ExactTimeAlignment, np.ndarray, np.ndarray, np.ndarray, int]:
    """Intersect model and GDEX exact times, then apply the optional prefix limit."""

    _validate_limit(limit)
    model_times = catalog.times_between(_catalog_time_bound(start), _catalog_time_bound(end))
    alignment = align_exact_times(reference.times, model_times, start, end)
    total_matched = int(alignment.matched_times.size)
    if total_matched == 0:
        raise DataValidationError(
            "No exact UTC timestamps are shared by GDEX and complete model target times "
            f"inside [{_timestamp_text(alignment.start)}, {_timestamp_text(alignment.end)})."
        )
    selected_count = total_matched if limit is None else min(limit, total_matched)
    if selected_count <= 0:
        raise DataValidationError("No matched GDEX/model samples remain after applying --limit.")
    selected_times = alignment.matched_times[:selected_count]
    selected_gdex_indices = alignment.matched_gdex_indices[:selected_count]
    selected_model_indices = alignment.matched_model_indices[:selected_count]
    return (
        alignment,
        selected_times,
        selected_gdex_indices,
        selected_model_indices,
        selected_count,
    )


def _shared_cell_validity(
    deterministic_prediction: np.ndarray,
    diffusion_prediction: np.ndarray,
    target: np.ndarray,
    gdex_valid: np.ndarray,
    land_sea_mask: np.ndarray,
) -> np.ndarray:
    """Return the common spatial/temporal mask used by both point estimators."""

    expected = gdex_valid.shape
    if (
        deterministic_prediction.ndim != 4
        or deterministic_prediction.shape[1] != 2
        or diffusion_prediction.shape != deterministic_prediction.shape
        or target.shape != deterministic_prediction.shape
        or expected
        != (
            deterministic_prediction.shape[0],
            *deterministic_prediction.shape[-2:],
        )
    ):
        raise ValueError("Paired predictions and target must share shape (B, 2, H, W).")
    binary_mask = (land_sea_mask == 0) | (land_sea_mask == 1)
    return (
        gdex_valid
        & binary_mask[None, :, :]
        & np.isfinite(target).all(axis=1)
        & np.isfinite(deterministic_prediction).all(axis=1)
        & np.isfinite(diffusion_prediction).all(axis=1)
    )


def _batch_index_and_seed(
    sampling_settings: Mapping[str, float | int], global_matched_index: int
) -> tuple[int, int]:
    inference_batch_size = int(sampling_settings["inference_batch_size"])
    batch_index = global_matched_index // inference_batch_size
    return batch_index, diffusion_batch_seed(int(sampling_settings["seed"]), batch_index)


def _d1_case_record(
    global_matched_index: int,
    timestamp: np.datetime64,
    deterministic_prediction: np.ndarray,
    target: np.ndarray,
    gdex_valid: np.ndarray,
    land_sea_mask: np.ndarray,
    wind_direction_min_speed: float,
) -> D1CaseRecord | None:
    """Create a sample record using only GDEX truth, mask, and D1 prediction."""

    active = gdex_valid & ((land_sea_mask == 0) | (land_sea_mask == 1))
    effective_mask = np.full(land_sea_mask.shape, -1, dtype=np.int8)
    effective_mask[active] = land_sea_mask[active]
    summary = summarize_sample(
        deterministic_prediction,
        target,
        effective_mask,
        wind_direction_min_speed=wind_direction_min_speed,
    )
    if summary.vector_rmse is None or summary.mean_truth_speed is None:
        return None
    return D1CaseRecord(
        index=int(global_matched_index),
        timestamp=np.datetime64(timestamp, "ns"),
        vector_rmse=float(summary.vector_rmse),
        mean_truth_speed=float(summary.mean_truth_speed),
    )


def _load_pyplot() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _format_metric(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.3f}"


def _metric_array(
    metrics: Mapping[str, Any], region: str, key: str, *, monthly: str | None = None
) -> float | None:
    if monthly is None:
        value = metrics["metrics"][region].get(key)
    else:
        value = metrics["monthly"][monthly]["metrics"][region].get(key)
    return None if value is None else float(value)


def _plot_regional_bars(
    deterministic_metrics: Mapping[str, Any],
    diffusion_metrics: Mapping[str, Any],
    destination: Path,
) -> list[Path]:
    plt = _load_pyplot()
    figure, axes = plt.subplots(2, 3, figsize=(18, 9), constrained_layout=True)
    metric_specs = (
        ("wind_speed_rmse", "Wind-speed RMSE (m/s)"),
        ("wind_direction_rmse_deg", "Wind-direction RMSE (degrees)"),
    )
    for row, (metric_key, metric_title) in enumerate(metric_specs):
        for column, region in enumerate(_REGIONS):
            axis = axes[row, column]
            values = [
                _metric_array(deterministic_metrics, region, metric_key),
                _metric_array(diffusion_metrics, region, metric_key),
            ]
            plot_values = [0.0 if value is None else value for value in values]
            bars = axis.bar(
                ["D1", "Diffusion mean"],
                plot_values,
                color=[_PLOT_COLORS["deterministic"], _PLOT_COLORS["diffusion"]],
                width=0.62,
            )
            finite_values = [value for value in values if value is not None]
            top = max(finite_values) if finite_values else 0.0
            axis.set_ylim(0.0, top * 1.18 if top > 0 else 1.0)
            axis.set_title(f"{_REGION_TITLES[region]} | {metric_title}", fontsize=13)
            axis.set_ylabel(metric_title, fontsize=11)
            axis.tick_params(axis="both", labelsize=10)
            axis.grid(axis="y", alpha=0.25, linestyle="--")
            axis.set_axisbelow(True)
            for bar, value in zip(bars, values, strict=True):
                label = "N/A" if value is None else f"{value:.3f}"
                axis.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + max(top * 0.025, 0.02),
                    label,
                    ha="center",
                    va="bottom",
                    fontsize=11,
                    fontweight="bold",
                )
    figure.suptitle(
        "GDEX truth: D1 and diffusion ensemble-mean wind errors by region",
        fontsize=17,
        fontweight="bold",
    )
    outputs = _save_figure(figure, destination, "regional_wind_metrics_comparison")
    plt.close(figure)
    return outputs


def _plot_monthly_lines(
    deterministic_metrics: Mapping[str, Any],
    diffusion_metrics: Mapping[str, Any],
    destination: Path,
    *,
    metric_key: str,
    ylabel: str,
    title: str,
    stem: str,
) -> list[Path]:
    plt = _load_pyplot()
    months = sorted(deterministic_metrics["monthly"])
    figure, axes = plt.subplots(1, 3, figsize=(18, 6.2), constrained_layout=True, sharex=True)
    for axis, region in zip(axes, _REGIONS, strict=True):
        deterministic_values = [
            np.nan
            if (value := _metric_array(deterministic_metrics, region, metric_key, monthly=month))
            is None
            else value
            for month in months
        ]
        diffusion_values = [
            np.nan
            if (value := _metric_array(diffusion_metrics, region, metric_key, monthly=month))
            is None
            else value
            for month in months
        ]
        axis.plot(
            months,
            deterministic_values,
            marker="o",
            linewidth=2.4,
            markersize=7,
            color=_PLOT_COLORS["deterministic"],
            label="D1",
        )
        axis.plot(
            months,
            diffusion_values,
            marker="s",
            linewidth=2.4,
            markersize=7,
            color=_PLOT_COLORS["diffusion"],
            label="Diffusion mean",
        )
        axis.set_title(_REGION_TITLES[region], fontsize=14, fontweight="bold")
        axis.set_xlabel("Month (UTC)", fontsize=11)
        axis.set_ylabel(ylabel, fontsize=11)
        axis.tick_params(axis="both", labelsize=10)
        axis.grid(alpha=0.25, linestyle="--")
        axis.legend(fontsize=11)
    figure.suptitle(title, fontsize=17, fontweight="bold")
    outputs = _save_figure(figure, destination, stem)
    plt.close(figure)
    return outputs


def _save_figure(figure: Any, destination: Path, stem: str) -> list[Path]:
    destination.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    for extension in ("png", "pdf"):
        path = destination / f"{stem}.{extension}"
        figure.savefig(path, dpi=180)
        outputs.append(path)
    return outputs


def _direction_error_degrees(prediction: np.ndarray, truth: np.ndarray) -> np.ndarray:
    predicted_angle = np.arctan2(prediction[1], prediction[0])
    truth_angle = np.arctan2(truth[1], truth[0])
    wrapped = np.remainder(predicted_angle - truth_angle + math.pi, 2.0 * math.pi) - math.pi
    return np.degrees(np.abs(wrapped))


def _plot_case(
    *,
    label: str,
    timestamp: str,
    global_index: int,
    seed: int,
    truth: np.ndarray,
    deterministic_prediction: np.ndarray,
    diffusion_prediction: np.ndarray,
    gdex_valid: np.ndarray,
    land_sea_mask: np.ndarray,
    latitude: np.ndarray,
    longitude: np.ndarray,
    wind_direction_min_speed: float,
    destination: Path,
) -> list[Path]:
    """Plot shared-scale truth, model fields, speed differences, and direction errors."""

    plt = _load_pyplot()
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize, TwoSlopeNorm
    from matplotlib.patches import Patch

    binary_mask = (land_sea_mask == 0) | (land_sea_mask == 1)
    shared = (
        gdex_valid
        & binary_mask
        & np.isfinite(truth).all(axis=0)
        & np.isfinite(deterministic_prediction).all(axis=0)
        & np.isfinite(diffusion_prediction).all(axis=0)
    )
    if not shared.any():
        raise DataValidationError(f"Case {label!r} has no mutually valid cells to plot.")
    truth_speed = np.hypot(truth[0], truth[1])
    deterministic_speed = np.hypot(deterministic_prediction[0], deterministic_prediction[1])
    diffusion_speed = np.hypot(diffusion_prediction[0], diffusion_prediction[1])
    speed_limit = max(
        float(truth_speed[shared].max()),
        float(deterministic_speed[shared].max()),
        float(diffusion_speed[shared].max()),
    )
    if not math.isfinite(speed_limit) or speed_limit <= 0:
        speed_limit = 1.0
    deterministic_speed_difference = deterministic_speed - truth_speed
    diffusion_speed_difference = diffusion_speed - truth_speed
    difference_limit = max(
        float(np.abs(deterministic_speed_difference[shared]).max()),
        float(np.abs(diffusion_speed_difference[shared]).max()),
    )
    if not math.isfinite(difference_limit) or difference_limit <= 1.0e-12:
        difference_limit = 1.0
    direction_valid = shared & (truth_speed >= wind_direction_min_speed)
    deterministic_direction = _direction_error_degrees(deterministic_prediction, truth)
    diffusion_direction = _direction_error_degrees(diffusion_prediction, truth)
    coordinate_span = max(float(np.ptp(longitude)), float(np.ptp(latitude)))
    if not math.isfinite(coordinate_span) or coordinate_span <= 0:
        raise DataValidationError("Case rendering requires finite coordinates with nonzero span.")
    quiver_scale = speed_limit / (0.15 * coordinate_span)
    lon_grid, lat_grid = np.meshgrid(longitude, latitude)
    step = max(1, min(truth.shape[-2:]) // 22)

    figure = plt.figure(figsize=(19, 14), constrained_layout=True)
    grid = figure.add_gridspec(3, 6, height_ratios=(1.15, 1.0, 1.0))
    top_axes = [figure.add_subplot(grid[0, index * 2 : (index + 1) * 2]) for index in range(3)]
    middle_axes = [figure.add_subplot(grid[1, index * 3 : (index + 1) * 3]) for index in range(2)]
    bottom_axes = [figure.add_subplot(grid[2, index * 3 : (index + 1) * 3]) for index in range(2)]

    def style_axis(axis: Any, title: str) -> None:
        axis.set_facecolor(_INVALID_COLOR)
        axis.set_title(title, fontsize=12.5, fontweight="bold")
        axis.set_xlabel("Longitude", fontsize=10.5)
        axis.set_ylabel("Latitude", fontsize=10.5)
        axis.tick_params(axis="both", labelsize=9.5)
        axis.set_xlim(float(longitude.min()), float(longitude.max()))
        axis.set_ylim(float(latitude.min()), float(latitude.max()))
        axis.set_aspect("equal", adjustable="box")

    top_fields = (
        (truth, "GDEX truth"),
        (deterministic_prediction, "D1 deterministic"),
        (diffusion_prediction, "Diffusion ensemble mean"),
    )
    top_norm = Normalize(vmin=0.0, vmax=speed_limit)
    for axis, (vector, title) in zip(top_axes, top_fields, strict=True):
        speed = np.hypot(vector[0], vector[1])
        axis.pcolormesh(
            longitude,
            latitude,
            np.ma.masked_where(~shared, speed),
            shading="auto",
            cmap="viridis",
            norm=top_norm,
        )
        axis.quiver(
            lon_grid[::step, ::step],
            lat_grid[::step, ::step],
            np.ma.masked_where(~shared[::step, ::step], vector[0, ::step, ::step]),
            np.ma.masked_where(~shared[::step, ::step], vector[1, ::step, ::step]),
            color="#111111",
            angles="xy",
            scale_units="xy",
            scale=quiver_scale,
            width=0.0018,
        )
        style_axis(axis, title)
    top_axes[0].legend(
        handles=[Patch(facecolor=_INVALID_COLOR, label="Invalid / excluded")],
        loc="upper right",
        fontsize=10,
        framealpha=0.9,
    )
    figure.colorbar(
        ScalarMappable(norm=top_norm, cmap="viridis"),
        ax=top_axes,
        location="right",
        shrink=0.9,
        pad=0.02,
        label="Wind speed (m/s)",
    )

    difference_norm = TwoSlopeNorm(vmin=-difference_limit, vcenter=0.0, vmax=difference_limit)
    for axis, values, title in zip(
        middle_axes,
        (deterministic_speed_difference, diffusion_speed_difference),
        ("D1 speed difference (D1 - GDEX)", "Diffusion speed difference (mean - GDEX)"),
        strict=True,
    ):
        axis.pcolormesh(
            longitude,
            latitude,
            np.ma.masked_where(~shared, values),
            shading="auto",
            cmap="RdBu_r",
            norm=difference_norm,
        )
        style_axis(axis, title)
    figure.colorbar(
        ScalarMappable(norm=difference_norm, cmap="RdBu_r"),
        ax=middle_axes,
        location="right",
        shrink=0.9,
        pad=0.02,
        label="Wind-speed difference (m/s)",
    )

    direction_norm = Normalize(vmin=0.0, vmax=180.0)
    for axis, values, title in zip(
        bottom_axes,
        (deterministic_direction, diffusion_direction),
        ("D1 circular direction error", "Diffusion circular direction error"),
        strict=True,
    ):
        axis.pcolormesh(
            longitude,
            latitude,
            np.ma.masked_where(~direction_valid, values),
            shading="auto",
            cmap="inferno_r",
            norm=direction_norm,
        )
        style_axis(axis, title)
        if not direction_valid.any():
            axis.text(
                0.5,
                0.5,
                "No cells above direction threshold",
                transform=axis.transAxes,
                ha="center",
                va="center",
                fontsize=11,
                bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
            )
    figure.colorbar(
        ScalarMappable(norm=direction_norm, cmap="inferno_r"),
        ax=bottom_axes,
        location="right",
        shrink=0.9,
        pad=0.02,
        label="Circular direction error (degrees)",
    )
    figure.suptitle(
        f"GDEX case {label}: {timestamp} | matched index={global_index}, seed={seed}",
        fontsize=17,
        fontweight="bold",
    )
    outputs = _save_figure(figure, destination, label)
    plt.close(figure)
    return outputs


def _render_cases(
    *,
    catalog: NetCDFCatalog,
    inference: WindInference,
    sampling_settings: Mapping[str, float | int],
    records: Sequence[D1CaseRecord],
    selected_times: np.ndarray,
    truth_field: GdexInterpolatedField,
    aligned_grid: StaticGrid,
    wind_direction_min_speed: float,
    output_dir: Path,
) -> tuple[dict[str, D1CaseRecord | None], list[dict[str, Any]], list[list[Path]]]:
    """Render at most four D1-selected cases, reusing identical selected times."""

    selected = select_d1_representative_cases(records)
    cases_dir = output_dir / "figures" / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    rendered_by_index: dict[int, dict[str, Any]] = {}
    rendered_paths_by_index: dict[int, list[Path]] = {}
    case_entries: list[dict[str, Any]] = []
    ordered_case_paths: list[list[Path]] = []

    for label in _CASE_ORDER:
        record = selected.get(label)
        if record is None:
            continue
        if record.index < 0 or record.index >= selected_times.size:
            raise DataValidationError(
                f"Selected case {label!r} index {record.index} is outside {selected_times.size} samples."
            )
        if record.timestamp != np.datetime64(selected_times[record.index], "ns"):
            raise DataValidationError(
                f"Selected case {label!r} timestamp does not match matched index {record.index}."
            )
        if record.index in rendered_by_index:
            first = rendered_by_index[record.index]
            reused_paths = rendered_paths_by_index[record.index]
            case_entries.append(
                {
                    **first,
                    "label": label,
                    "selection": {
                        "vector_rmse": record.vector_rmse,
                        "mean_truth_speed": record.mean_truth_speed,
                    },
                    "reused_from_label": first["label"],
                    "figures": [artifact_path(path) for path in reused_paths],
                }
            )
            ordered_case_paths.append(reused_paths)
            continue

        timestamp = np.datetime64(selected_times[record.index], "ns")
        dataset = UVDownscalerInferenceDataset(catalog, inference.statistics, times=[timestamp])
        try:
            batch = next(iter(DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)))
            batch_index, seed = _batch_index_and_seed(sampling_settings, record.index)
            with torch.no_grad():
                deterministic_pair = inference.deterministic_prediction(batch)
                members, diffusion_mean = inference.diffusion_ensemble(
                    batch, seed=seed, deterministic=deterministic_pair
                )
            if members.shape[0] != int(sampling_settings["ensemble_members"]):
                raise DataValidationError(
                    f"Case {label!r} returned {members.shape[0]} members; expected "
                    f"{sampling_settings['ensemble_members']}."
                )
            deterministic_prediction = deterministic_pair[0][0].detach().cpu().numpy()
            diffusion_prediction = diffusion_mean[0].detach().cpu().numpy()
            truth = np.stack(
                (
                    truth_field.u10[record.index],
                    truth_field.v10[record.index],
                ),
                axis=0,
            )
            gdex_valid = truth_field.valid[record.index]
            shared = _shared_cell_validity(
                deterministic_prediction[None, ...],
                diffusion_prediction[None, ...],
                truth[None, ...],
                gdex_valid[None, ...],
                aligned_grid.land_sea_mask,
            )[0]
            figure_paths = _plot_case(
                label=label,
                timestamp=_timestamp_text(timestamp),
                global_index=record.index,
                seed=seed,
                truth=truth,
                deterministic_prediction=deterministic_prediction,
                diffusion_prediction=diffusion_prediction,
                gdex_valid=gdex_valid,
                land_sea_mask=aligned_grid.land_sea_mask,
                latitude=aligned_grid.latitude,
                longitude=aligned_grid.longitude,
                wind_direction_min_speed=wind_direction_min_speed,
                destination=cases_dir,
            )
            deterministic_case_metrics = GdexRegionAccumulator(wind_direction_min_speed)
            deterministic_case_metrics.add(
                deterministic_prediction[None, ...],
                truth[None, ...],
                shared[None, ...],
            )
            diffusion_case_metrics = GdexRegionAccumulator(wind_direction_min_speed)
            diffusion_case_metrics.add(
                diffusion_prediction[None, ...],
                truth[None, ...],
                shared[None, ...],
            )
            deterministic_metric_result = deterministic_case_metrics.result()
            diffusion_metric_result = diffusion_case_metrics.result()
            rendered = {
                "label": label,
                "index": record.index,
                "timestamp": _timestamp_text(timestamp),
                "batch_index": batch_index,
                "seed": seed,
                "selection": {
                    "vector_rmse": record.vector_rmse,
                    "mean_truth_speed": record.mean_truth_speed,
                },
                "case_metrics": {
                    "deterministic": deterministic_metric_result,
                    "diffusion": diffusion_metric_result,
                },
                "reused_from_label": None,
                "figures": [artifact_path(path) for path in figure_paths],
            }
        finally:
            close_worker_files(dataset)
        rendered_by_index[record.index] = rendered
        rendered_paths_by_index[record.index] = figure_paths
        case_entries.append(rendered)
        ordered_case_paths.append(figure_paths)

    return selected, case_entries, ordered_case_paths


def _metric_comparison_value(paired: Mapping[str, Any], region: str, metric: str) -> dict[str, Any]:
    return paired["regions"][region][metric]


def _write_summary(
    path: Path,
    *,
    destination: Path,
    deterministic_metrics: Mapping[str, Any],
    diffusion_metrics: Mapping[str, Any],
    paired_comparison: Mapping[str, Any],
    alignment: Mapping[str, Any],
    deterministic_checkpoint: Path,
    diffusion_checkpoint: Path,
    gdex_file: Path,
    mask_file: Path,
    sampling_settings: Mapping[str, float | int],
    boundary_extension: Mapping[str, Any],
    aligned_fingerprint: str,
    cases: Sequence[Mapping[str, Any]],
    metric_figures: Mapping[str, list[Path]],
    wind_direction_min_speed: float,
) -> None:
    interpolation = alignment["interpolation"]
    boundary_mode = str(interpolation["boundary_mode"])
    boundary_extension_used = bool(interpolation["boundary_extension_used"])
    boundary_outside_points_total = int(interpolation["boundary_outside_points_total"])
    latitude_extension = boundary_extension["latitude"]
    longitude_extension = boundary_extension["longitude"]
    if boundary_mode == "reject":
        boundary_rule = (
            "- 边界策略为 `reject`: 目标网格必须全部位于 GDEX 源覆盖范围内, "
            "所有目标像元采用严格内部双线性插值, 不进行空间外推或边界值延拓 "
            "(无空间外推)。"
        )
    else:
        boundary_rule = (
            f"- 边界策略为 `{boundary_mode}`: 目标网格超出 GDEX 源范围时使用最近边界节点延拓。"
        )
    lines = [
        "# GDEX 真值下 D1 与海陆双头扩散模型评估",
        "",
        "## 输入与口径",
        "",
        f"- 评估窗口: `[{alignment['period']['start']}, {alignment['period']['end']})`, "
        "起始包含, 结束不包含。",
        f"- GDEX 真值: `{artifact_path(gdex_file)}`, 变量 `u10`/`v10`, 物理单位 m s-1。",
        f"- 确定性模型 D1: `{artifact_path(deterministic_checkpoint)}`。",
        f"- 扩散模型: `{artifact_path(diffusion_checkpoint)}`, `diffusion_head_mode=land_sea`; "
        f"指标使用 {sampling_settings['ensemble_members']} 成员集合均值。",
        f"- 扩散采样: {sampling_settings['sampler_steps']} 步 Heun、"
        f"seed={sampling_settings['seed']}、"
        f"inference_batch_size={sampling_settings['inference_batch_size']}; "
        "采样设置取自扩散 checkpoint 内嵌配置, 忽略当前 YAML 中对应采样默认值。",
        "- 显式 D1 checkpoint 与扩散 checkpoint 内嵌的确定性权重、head mode、"
        "training_statistics 和 data_contract 已逐项核验一致。",
        "- 海陆掩码文件: "
        f"`{artifact_path(mask_file)}`; 已按坐标一对一映射到 checkpoint 模型网格, "
        f"对齐后网格/掩码指纹为 `{aligned_fingerprint}`。",
        "- 现有 checkpoint 未嵌入掩码内容哈希, 因此本次不能独立核验训练时使用的掩码; "
        "可以确认的是模型输入与评分读取了同一份显式掩码文件。",
        "- 时间匹配只取 GDEX 与模型完整目标时刻的精确 UTC 交集, 不做时间插值。",
        f"- 共匹配 {alignment['time_alignment']['matched_times']} 个时刻; "
        f"最终评估 {alignment['selected_samples']} 个样本"
        + (
            f" (`--limit {alignment['limit']}` 取前 N 个匹配样本)。"
            if alignment["limit"] is not None
            else "。"
        ),
        "- GDEX 先在物理 u/v 分量上做空间双线性插值。",
        boundary_rule,
        "  目标坐标超出 GDEX 源范围计数: 纬度="
        f"{latitude_extension['outside_points']}, 经度="
        f"{longitude_extension['outside_points']}"
        f" (西侧 {longitude_extension['below_source_points']}, "
        f"东侧 {longitude_extension['above_source_points']}); "
        f"总外延点数={boundary_outside_points_total}, "
        f"是否触发边界延拓={'是' if boundary_extension_used else '否'}。",
        "- GDEX 插值所需四个源角点任一缺测或非有限时, 该目标像元判为无效; "
        "D1 与扩散指标使用完全相同的有效像元集合。",
        f"- 风速 RMSE 使用预测与 GDEX 风速之差; 风向 RMSE 使用 `atan2(v,u)` "
        f"最短圆周差, 并仅统计 GDEX 风速 >= {wind_direction_min_speed:g} m s-1 的真值像元。",
        "",
        "## 全区域与海陆指标",
        "",
    ]
    for region in _REGIONS:
        lines.extend(
            [
                f"### {_REGION_LABELS[region]}",
                "",
                "| 模型 | 风速 RMSE (m/s) | 风向 RMSE (°) | 矢量 RMSE (m/s) |",
                "| --- | ---: | ---: | ---: |",
                "| D1 | "
                + " | ".join(
                    _format_metric(_metric_array(deterministic_metrics, region, metric))
                    for metric in (
                        "wind_speed_rmse",
                        "wind_direction_rmse_deg",
                        "vector_rmse",
                    )
                )
                + " |",
                "| 扩散集合均值 | "
                + " | ".join(
                    _format_metric(_metric_array(diffusion_metrics, region, metric))
                    for metric in (
                        "wind_speed_rmse",
                        "wind_direction_rmse_deg",
                        "vector_rmse",
                    )
                )
                + " |",
                "",
                "| 指标 | D1 | 扩散均值 | 扩散-D1 | 相对变化 |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for metric in ("wind_speed_rmse", "wind_direction_rmse_deg"):
            item = _metric_comparison_value(paired_comparison, region, metric)
            delta = item["delta_diffusion_minus_deterministic"]
            percent = item["percent_change"]
            lines.append(
                f"| {_METRIC_LABELS[metric]} | {_format_metric(item['deterministic'])} | "
                f"{_format_metric(item['diffusion'])} | {_format_metric(delta)} | "
                f"{'N/A' if percent is None else f'{percent:+.2f}%'} |"
            )
        lines.append("")

    lines.extend(
        [
            "## 月度指标",
            "",
            "| 月份 | 区域 | D1 风速 RMSE | 扩散风速 RMSE | D1 风向 RMSE | 扩散风向 RMSE |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for month in sorted(deterministic_metrics["monthly"]):
        for region in _REGIONS:
            lines.append(
                f"| {month} | {_REGION_LABELS[region]} | "
                f"{_format_metric(_metric_array(deterministic_metrics, region, 'wind_speed_rmse', monthly=month))} | "
                f"{_format_metric(_metric_array(diffusion_metrics, region, 'wind_speed_rmse', monthly=month))} | "
                f"{_format_metric(_metric_array(deterministic_metrics, region, 'wind_direction_rmse_deg', monthly=month))} | "
                f"{_format_metric(_metric_array(diffusion_metrics, region, 'wind_direction_rmse_deg', monthly=month))} |"
            )
    lines.extend(
        [
            "",
            "## 代表性样例",
            "",
            "案例只依据 GDEX 真值、海陆掩码和 D1 样本指标选择; 扩散预测不参与选择。",
            "",
            "| 类别 | 目标时间 | 匹配索引 | D1 矢量 RMSE | 平均真值风速 | seed | 复用 |",
            "| --- | --- | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for case in cases:
        lines.append(
            f"| {_CASE_LABELS.get(str(case['label']), str(case['label']))} | {case['timestamp']} | "
            f"{case['index']} | {case['selection']['vector_rmse']:.3f} | "
            f"{case['selection']['mean_truth_speed']:.3f} | {case['seed']} | "
            f"{case['reused_from_label'] or '否'} |"
        )
    lines.extend(["", "## 图表", ""])
    for stem, paths in metric_figures.items():
        for figure_path in paths:
            relative = figure_path.relative_to(destination).as_posix()
            lines.append(f"- {stem}: [{relative}]({relative})")
    for case in cases:
        for figure_path in _entry_paths(case, destination):
            relative = figure_path.relative_to(destination).as_posix()
            lines.append(f"- 案例 {case['label']}: [{relative}]({relative})")
    lines.extend(
        [
            "",
            "## 限制",
            "",
            "- GDEX 按自身时间采样, 本次仅使用与模型完整目标时刻精确相交的样本; 不补造中间时次。",
            "- 正式评估采用 `reject`: 目标坐标超出 GDEX 源范围时会在模型推理前失败, "
            "不进行空间外推或边界值延拓。",
            "- 扩散指标针对集合均值, 不包含 CRPS、spread-skill 等概率评估结论。",
            "- 现有 checkpoint 不含训练掩码内容哈希, 训练时掩码一致性仍是 provenance 限制。",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def generate_gdex_report(
    config: ProjectConfig,
    *,
    deterministic_checkpoint: str | Path,
    diffusion_checkpoint: str | Path,
    gdex_file: str | Path,
    mask_file: str | Path,
    start: str | np.datetime64 | datetime,
    end: str | np.datetime64 | datetime,
    output_dir: str | Path,
    device_request: str = "auto",
    limit: int | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Path]:
    """Run a no-HR-target paired evaluation against GDEX and write the report."""

    _validate_limit(limit)
    deterministic_path = _resolve_existing_file(
        deterministic_checkpoint, "Deterministic D1 checkpoint"
    )
    diffusion_path = _resolve_existing_file(diffusion_checkpoint, "Diffusion checkpoint")
    gdex_path = _resolve_existing_file(gdex_file, "GDEX reference NetCDF")
    mask_path = _resolve_existing_file(mask_file, "Static mask NetCDF")
    destination = Path(output_dir).expanduser().resolve()

    deterministic_payload = load_checkpoint_payload(deterministic_path)
    diffusion_payload = load_checkpoint_payload(diffusion_path)
    sampling_settings = _validate_checkpoint_payloads(deterministic_payload, diffusion_payload)
    checkpoint_compatibility = _checkpoint_compatibility_summary(
        deterministic_payload, diffusion_payload
    )
    native_grid, aligned_grid, native_fingerprint, aligned_fingerprint = _prepare_static_grid(
        mask_path, deterministic_payload, diffusion_payload
    )

    runtime_config = copy.deepcopy(config)
    runtime_config.data.static_file = str(mask_path)
    catalog = NetCDFCatalog(runtime_config)
    _validate_catalog_grid(catalog, mask_path, aligned_grid)

    reference = load_gdex_reference(gdex_path)
    alignment, selected_times, selected_gdex_indices, _, selected_count = _exact_time_selection(
        catalog,
        reference,
        start=start,
        end=end,
        limit=limit,
    )
    truth_field = interpolate_gdex_reference(
        reference,
        aligned_grid.latitude,
        aligned_grid.longitude,
        time_indices=selected_gdex_indices,
        boundary_mode="reject",
    )
    if truth_field.boundary_mode != "reject" or not np.array_equal(
        truth_field.times, selected_times
    ):
        raise DataValidationError("Interpolated GDEX fields do not match the selected times.")
    boundary_outside_points_total = int(
        truth_field.boundary_extension["latitude"]["outside_points"]
        + truth_field.boundary_extension["longitude"]["outside_points"]
    )
    boundary_extension_used = boundary_outside_points_total > 0
    strictly_no_spatial_extrapolation = (
        truth_field.boundary_mode == "reject" and not boundary_extension_used
    )
    if not strictly_no_spatial_extrapolation:
        raise DataValidationError(
            "Formal GDEX evaluation must remain strictly within the source coverage."
        )

    device = resolve_device(device_request)
    inference = WindInference(
        "diffusion",
        str(diffusion_path),
        device,
        sampling_settings,
        runtime_config,
    )
    inference_batch_size = int(sampling_settings["inference_batch_size"])
    dataset = UVDownscalerInferenceDataset(catalog, inference.statistics, times=selected_times)
    loader = DataLoader(
        dataset,
        batch_size=inference_batch_size,
        shuffle=False,
        num_workers=0,
    )
    deterministic_accumulator = GdexMetricsAccumulator(
        runtime_config.evaluation.wind_direction_min_speed
    )
    diffusion_accumulator = GdexMetricsAccumulator(
        runtime_config.evaluation.wind_direction_min_speed
    )
    d1_case_records: list[D1CaseRecord] = []
    offset = 0
    try:
        with torch.no_grad():
            for batch in loader:
                batch_size = int(batch["wind"].shape[0])
                _, seed = _batch_index_and_seed(sampling_settings, offset)
                input_mask_values = batch["mask"][:, 0].detach().cpu().numpy().astype(np.int8)
                expected_mask = np.broadcast_to(
                    aligned_grid.land_sea_mask[None, :, :], input_mask_values.shape
                )
                if not np.array_equal(input_mask_values, expected_mask):
                    raise DataValidationError(
                        "Inference dataset mask differs from the explicit aligned scoring mask."
                    )
                deterministic_pair = inference.deterministic_prediction(batch)
                members, diffusion_mean = inference.diffusion_ensemble(
                    batch, seed=seed, deterministic=deterministic_pair
                )
                if members.shape[0] != int(sampling_settings["ensemble_members"]):
                    raise DataValidationError(
                        f"Diffusion batch returned {members.shape[0]} members; expected "
                        f"{sampling_settings['ensemble_members']}."
                    )
                deterministic_prediction = deterministic_pair[0].detach().cpu().numpy()
                diffusion_prediction = diffusion_mean.detach().cpu().numpy()
                del members

                target = np.stack(
                    (
                        truth_field.u10[offset : offset + batch_size],
                        truth_field.v10[offset : offset + batch_size],
                    ),
                    axis=1,
                )
                gdex_valid = truth_field.valid[offset : offset + batch_size]
                shared_validity = _shared_cell_validity(
                    deterministic_prediction,
                    diffusion_prediction,
                    target,
                    gdex_valid,
                    aligned_grid.land_sea_mask,
                )
                batch_times = selected_times[offset : offset + batch_size]
                deterministic_accumulator.add(
                    deterministic_prediction,
                    target,
                    aligned_grid.land_sea_mask,
                    batch_times,
                    shared_validity=shared_validity,
                )
                diffusion_accumulator.add(
                    diffusion_prediction,
                    target,
                    aligned_grid.land_sea_mask,
                    batch_times,
                    shared_validity=shared_validity,
                )
                for local_index in range(batch_size):
                    global_index = offset + local_index
                    case_record = _d1_case_record(
                        global_index,
                        selected_times[global_index],
                        deterministic_prediction[local_index],
                        target[local_index],
                        gdex_valid[local_index],
                        aligned_grid.land_sea_mask,
                        runtime_config.evaluation.wind_direction_min_speed,
                    )
                    if case_record is not None:
                        d1_case_records.append(case_record)
                offset += batch_size
    finally:
        close_worker_files(dataset)
    if offset != selected_count:
        raise DataValidationError(
            f"Evaluated {offset} samples but expected selected count {selected_count}."
        )

    deterministic_result = deterministic_accumulator.result()
    diffusion_result = diffusion_accumulator.result()
    if int(deterministic_result["metrics"]["all"]["cells"]) == 0:
        raise MissingDataError(
            "No mutually valid GDEX/model cells remain after finite and land/sea mask filtering."
        )
    for region in _REGIONS:
        for count_key in ("samples", "cells", "direction_cells"):
            if (
                deterministic_result["metrics"][region][count_key]
                != diffusion_result["metrics"][region][count_key]
            ):
                raise DataValidationError(
                    f"Paired {region} denominator {count_key!r} differs between D1 and diffusion."
                )
    paired_comparison = compare_gdex_paired_metrics(deterministic_result, diffusion_result)

    metrics_dir = destination / "metrics"
    figures_dir = destination / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    period = {
        "start": _timestamp_text(alignment.start),
        "end": _timestamp_text(alignment.end),
        "end_exclusive": True,
    }
    deterministic_metrics_payload = {
        "stage": "deterministic",
        "checkpoint": artifact_path(deterministic_path),
        "truth_source": artifact_path(gdex_path),
        "period": period,
        **deterministic_result,
    }
    diffusion_metrics_payload = {
        "stage": "diffusion",
        "head_mode": "land_sea",
        "checkpoint": artifact_path(diffusion_path),
        "truth_source": artifact_path(gdex_path),
        "ensemble_members": int(sampling_settings["ensemble_members"]),
        "period": period,
        **diffusion_result,
    }
    paired_payload = {
        "truth_source": artifact_path(gdex_path),
        "deterministic_checkpoint": artifact_path(deterministic_path),
        "diffusion_checkpoint": artifact_path(diffusion_path),
        "period": period,
        "checkpoint_compatibility": checkpoint_compatibility,
        **paired_comparison,
    }

    selected_cases, case_entries, _ = _render_cases(
        catalog=catalog,
        inference=inference,
        sampling_settings=sampling_settings,
        records=d1_case_records,
        selected_times=selected_times,
        truth_field=truth_field,
        aligned_grid=aligned_grid,
        wind_direction_min_speed=runtime_config.evaluation.wind_direction_min_speed,
        output_dir=destination,
    )
    case_summary_payload = {
        "period": period,
        "selection_basis": "GDEX truth, shared binary land/sea mask, and D1 prediction only",
        "selection_rules": _CASE_RULES,
        "selected": {
            label: case_record_to_dict(record) for label, record in selected_cases.items()
        },
        "cases": case_entries,
    }

    alignment_payload = {
        "period": period,
        "time_alignment": alignment.summary(),
        "limit": limit,
        "matched_before_limit": int(alignment.matched_times.size),
        "selected_samples": selected_count,
        "selected_first_time": _timestamp_text(selected_times[0]),
        "selected_last_time": _timestamp_text(selected_times[-1]),
        "interpolation": {
            "spatial_method": "bilinear on physical u10/v10",
            "temporal_method": "none (exact UTC timestamp intersection)",
            "boundary_mode": truth_field.boundary_mode,
            "boundary_extension": truth_field.boundary_extension,
            "boundary_outside_points_total": boundary_outside_points_total,
            "boundary_extension_used": boundary_extension_used,
            "strictly_no_spatial_extrapolation": strictly_no_spatial_extrapolation,
            "missing_source_corner_rule": (
                "any non-finite corner among the four bilinear source points invalidates the cell"
            ),
        },
        "shared_valid_cells": {
            region: deterministic_result["metrics"][region]["cells"] for region in _REGIONS
        },
        "shared_direction_cells": {
            region: deterministic_result["metrics"][region]["direction_cells"]
            for region in _REGIONS
        },
        "wind_direction_min_speed_mps": runtime_config.evaluation.wind_direction_min_speed,
        "grid": {
            "shape": list(catalog.shape),
            "source": "checkpoint output grid aligned to explicit mask file",
            "native_static_shape": [
                int(native_grid.latitude.size),
                int(native_grid.longitude.size),
            ],
            "aligned_latitude": {
                "first": float(aligned_grid.latitude[0]),
                "last": float(aligned_grid.latitude[-1]),
            },
            "aligned_longitude": {
                "first": float(aligned_grid.longitude[0]),
                "last": float(aligned_grid.longitude[-1]),
            },
        },
        "static_mask": {
            "file": artifact_path(mask_path),
            "native_fingerprint": native_fingerprint,
            "aligned_fingerprint": aligned_fingerprint,
            "values": [int(value) for value in np.unique(aligned_grid.land_sea_mask)],
            "inference_and_scoring_use_same_file": True,
            "checkpoint_embeds_mask_content_hash": False,
            "training_mask_verified": False,
        },
    }

    metric_figures = {
        "regional_wind_metrics_comparison": _plot_regional_bars(
            deterministic_result, diffusion_result, figures_dir
        ),
        "monthly_wind_speed_comparison": _plot_monthly_lines(
            deterministic_result,
            diffusion_result,
            figures_dir,
            metric_key="wind_speed_rmse",
            ylabel="Wind-speed RMSE (m/s)",
            title="Monthly wind-speed RMSE against GDEX truth",
            stem="monthly_wind_speed_comparison",
        ),
        "monthly_wind_direction_comparison": _plot_monthly_lines(
            deterministic_result,
            diffusion_result,
            figures_dir,
            metric_key="wind_direction_rmse_deg",
            ylabel="Wind-direction RMSE (degrees)",
            title="Monthly wind-direction RMSE against GDEX truth",
            stem="monthly_wind_direction_comparison",
        ),
    }

    deterministic_metrics_path = metrics_dir / "deterministic.json"
    diffusion_metrics_path = metrics_dir / "diffusion.json"
    paired_path = metrics_dir / "paired_comparison.json"
    alignment_path = metrics_dir / "alignment.json"
    case_summary_path = destination / "case_summary.json"
    summary_path = destination / "summary.md"
    _write_json(deterministic_metrics_path, deterministic_metrics_payload)
    _write_json(diffusion_metrics_path, diffusion_metrics_payload)
    _write_json(paired_path, paired_payload)
    _write_json(alignment_path, alignment_payload)
    _write_json(case_summary_path, case_summary_payload)
    _write_summary(
        summary_path,
        destination=destination,
        deterministic_metrics=deterministic_metrics_payload,
        diffusion_metrics=diffusion_metrics_payload,
        paired_comparison=paired_comparison,
        alignment=alignment_payload,
        deterministic_checkpoint=deterministic_path,
        diffusion_checkpoint=diffusion_path,
        gdex_file=gdex_path,
        mask_file=mask_path,
        sampling_settings=sampling_settings,
        boundary_extension=truth_field.boundary_extension,
        aligned_fingerprint=aligned_fingerprint,
        cases=case_entries,
        metric_figures=metric_figures,
        wind_direction_min_speed=runtime_config.evaluation.wind_direction_min_speed,
    )

    all_figure_paths = [
        *metric_figures["regional_wind_metrics_comparison"],
        *metric_figures["monthly_wind_speed_comparison"],
        *metric_figures["monthly_wind_direction_comparison"],
        *[path for entry in case_entries for path in _entry_paths(entry, destination)],
    ]
    metadata_path = destination / "metadata.json"
    metadata = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "inputs": {
            "config": None if config_path is None else artifact_path(config_path),
            "data_root": artifact_path(Path(runtime_config.data.root)),
            "deterministic_checkpoint": artifact_path(deterministic_path),
            "diffusion_checkpoint": artifact_path(diffusion_path),
            "gdex_file": artifact_path(gdex_path),
            "mask_file": artifact_path(mask_path),
            "output_dir": artifact_path(destination),
        },
        "input_sha256": {
            "deterministic_checkpoint": _file_sha256(deterministic_path),
            "diffusion_checkpoint": _file_sha256(diffusion_path),
            "gdex_file": _file_sha256(gdex_path),
            "mask_file": _file_sha256(mask_path),
        },
        "period": period,
        "samples": selected_count,
        "limit": limit,
        "matched_times_before_limit": int(alignment.matched_times.size),
        "diffusion_sampling": {key: sampling_settings[key] for key in _DIFFUSION_SETTING_KEYS},
        "checkpoint_compatibility": checkpoint_compatibility,
        "sampling_source": "diffusion checkpoint embedded config",
        "sampling_seed_rule": (
            "seed = checkpoint diffusion.seed + "
            "(global_matched_index // checkpoint diffusion.inference_batch_size)"
        ),
        "grid_alignment": {
            "native_static_shape": [
                int(native_grid.latitude.size),
                int(native_grid.longitude.size),
            ],
            "model_shape": list(catalog.shape),
            "model_first_last_latitude": [
                float(aligned_grid.latitude[0]),
                float(aligned_grid.latitude[-1]),
            ],
            "model_first_last_longitude": [
                float(aligned_grid.longitude[0]),
                float(aligned_grid.longitude[-1]),
            ],
            "coordinate_alignment_tolerance_degrees": 1.0e-5,
            "native_static_grid_fingerprint": native_fingerprint,
            "aligned_static_grid_fingerprint": aligned_fingerprint,
            "checkpoint_embeds_mask_content_hash": False,
            "training_mask_verified": False,
            "inference_and_scoring_use_same_explicit_mask_file": True,
        },
        "boundary_outside_points_total": boundary_outside_points_total,
        "boundary_extension_used": boundary_extension_used,
        "boundary_extension": truth_field.boundary_extension,
        "cases": case_entries,
        "validation": {
            "deterministic_stage_correct": True,
            "diffusion_stage_correct": True,
            "diffusion_head_mode_land_sea": True,
            "embedded_deterministic_state_matches_d1": True,
            "embedded_deterministic_training_statistics_match_d1": True,
            "embedded_deterministic_data_contract_matches_d1": True,
            "checkpoint_and_catalog_grids_match_static_mask": True,
            "inference_never_reads_high_resolution_target_values": True,
            "exact_time_intersection_nonempty": True,
            "temporal_interpolation": False,
            "spatial_boundary_mode": truth_field.boundary_mode,
            "strictly_no_spatial_extrapolation": strictly_no_spatial_extrapolation,
            "shared_validity_for_both_models": True,
            "paired_region_denominators_equal": True,
            "ensemble_members_match_checkpoint": True,
            "d1_case_selection_independent_of_diffusion": True,
        },
        "output_files": [
            artifact_path(path)
            for path in (
                deterministic_metrics_path,
                diffusion_metrics_path,
                paired_path,
                alignment_path,
                case_summary_path,
                summary_path,
                *all_figure_paths,
                metadata_path,
            )
        ],
    }
    _write_json(metadata_path, metadata)

    returned: dict[str, Path] = {
        "metadata": metadata_path,
        "summary": summary_path,
        "deterministic_metrics": deterministic_metrics_path,
        "diffusion_metrics": diffusion_metrics_path,
        "paired_comparison": paired_path,
        "alignment": alignment_path,
        "case_summary": case_summary_path,
        "figures_dir": figures_dir,
    }
    for stem, paths in metric_figures.items():
        for path in paths:
            returned[f"{stem}_{path.suffix.lstrip('.')}"] = path
    for label in _CASE_ORDER:
        matching_entry = next((entry for entry in case_entries if entry["label"] == label), None)
        if matching_entry is None:
            continue
        for relative_path in matching_entry["figures"]:
            path = Path(relative_path)
            if not path.is_absolute():
                path = Path.cwd() / path
            returned[f"case_{label}_{path.suffix.lstrip('.')}"] = path.resolve()
    return returned


def _entry_paths(entry: Mapping[str, Any], destination: Path) -> list[Path]:
    paths: list[Path] = []
    for raw in entry["figures"]:
        candidate = Path(str(raw))
        if candidate.is_absolute():
            paths.append(candidate)
            continue
        cwd_candidate = (Path.cwd() / candidate).resolve()
        if cwd_candidate.exists():
            paths.append(cwd_candidate)
        else:
            paths.append((destination / candidate).resolve())
    return paths
