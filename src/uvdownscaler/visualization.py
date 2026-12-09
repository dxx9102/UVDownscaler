"""Deterministic evaluation figures and representative test-case diagnostics."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from uvdownscaler.config import ProjectConfig
from uvdownscaler.data import NetCDFCatalog, UVDownscalerDataset, close_worker_files
from uvdownscaler.inference import WindInference, inference_loader_batch_size, resolve_device

_REGIONS = ("all", "land", "sea")
_SPEED_BINS = ((0.0, 3.0), (3.0, 5.0), (5.0, 8.0), (8.0, 12.0), (12.0, math.inf))
_CASE_ORDER = ("typical", "sea_high_wind", "best_improvement", "model_degradation")


def select_representative_cases(records: list[dict[str, Any]]) -> dict[str, dict[str, Any] | None]:
    """Select stable, unique sample records using documented score rules."""

    if not records:
        raise ValueError("Cannot select representative cases from an empty sample list.")
    finite_records = [record for record in records if math.isfinite(record["model_rmse"])]
    if not finite_records:
        raise ValueError("No finite sample metrics are available for case selection.")
    median_rmse = float(np.median([record["model_rmse"] for record in finite_records]))
    ranked: dict[str, list[dict[str, Any]]] = {
        "typical": sorted(
            finite_records,
            key=lambda item: (abs(item["model_rmse"] - median_rmse), item["index"]),
        ),
        "sea_high_wind": sorted(
            (item for item in finite_records if item["sea_high_wind_cells"] > 0),
            key=lambda item: (
                -item["sea_high_wind_cells"],
                -item["sea_high_wind_rmse"],
                item["index"],
            ),
        ),
        "best_improvement": sorted(
            (item for item in finite_records if item["baseline_rmse"] > item["model_rmse"]),
            key=lambda item: (-(item["baseline_rmse"] - item["model_rmse"]), item["index"]),
        ),
        "model_degradation": sorted(
            finite_records,
            key=lambda item: (item["baseline_rmse"] - item["model_rmse"], item["index"]),
        ),
    }
    selected: dict[str, dict[str, Any] | None] = {}
    used_indices: set[int] = set()
    for label in _CASE_ORDER:
        candidate = next(
            (
                item
                for item in ranked[label]
                if item["index"] not in used_indices
                and (label != "model_degradation" or item["model_rmse"] > item["baseline_rmse"])
            ),
            None,
        )
        selected[label] = candidate
        if candidate is not None:
            used_indices.add(candidate["index"])
    return selected


class _GridSums:
    """Float64 streaming sums for per-cell deterministic errors and raw residuals."""

    def __init__(self, shape: tuple[int, int]) -> None:
        self.count = 0
        self.pixel_count = np.zeros(shape, dtype=np.int64)
        self.model_sse = np.zeros(shape, dtype=np.float64)
        self.baseline_sse = np.zeros(shape, dtype=np.float64)
        self.residual_u_sum = np.zeros(shape, dtype=np.float64)
        self.residual_v_sum = np.zeros(shape, dtype=np.float64)
        self.residual_u_square = np.zeros(shape, dtype=np.float64)
        self.residual_v_square = np.zeros(shape, dtype=np.float64)
        self.residual_norm_sum = np.zeros(shape, dtype=np.float64)
        self.residual_norm_square = np.zeros(shape, dtype=np.float64)

    def add(self, prediction: np.ndarray, baseline: np.ndarray, target: np.ndarray) -> None:
        valid = (
            np.isfinite(prediction).all(axis=0)
            & np.isfinite(baseline).all(axis=0)
            & np.isfinite(target).all(axis=0)
        )
        model_error = np.where(valid[None], prediction - target, 0.0)
        baseline_error = np.where(valid[None], baseline - target, 0.0)
        residual = target - prediction
        residual = np.where(valid[None], residual, 0.0)
        self.model_sse += np.square(model_error, dtype=np.float64).sum(axis=0)
        self.baseline_sse += np.square(baseline_error, dtype=np.float64).sum(axis=0)
        self.residual_u_sum += residual[0]
        self.residual_v_sum += residual[1]
        self.residual_u_square += np.square(residual[0], dtype=np.float64)
        self.residual_v_square += np.square(residual[1], dtype=np.float64)
        residual_norm = np.linalg.norm(residual, axis=0)
        self.residual_norm_sum += residual_norm
        self.residual_norm_square += np.square(residual_norm, dtype=np.float64)
        self.pixel_count += valid
        self.count += 1

    def arrays(self) -> dict[str, np.ndarray]:
        if self.count == 0:
            raise ValueError("No samples were accumulated for grid statistics.")
        return {
            "valid_sample_count": self.pixel_count,
            "model_vector_rmse_mps": np.sqrt(
                np.divide(
                    self.model_sse,
                    self.pixel_count,
                    out=np.full_like(self.model_sse, np.nan),
                    where=self.pixel_count > 0,
                )
            ),
            "baseline_vector_rmse_mps": np.sqrt(
                np.divide(
                    self.baseline_sse,
                    self.pixel_count,
                    out=np.full_like(self.baseline_sse, np.nan),
                    where=self.pixel_count > 0,
                )
            ),
            "diffusion_residual_u_mean_mps": np.divide(
                self.residual_u_sum,
                self.pixel_count,
                out=np.full_like(self.residual_u_sum, np.nan),
                where=self.pixel_count > 0,
            ),
            "diffusion_residual_v_mean_mps": np.divide(
                self.residual_v_sum,
                self.pixel_count,
                out=np.full_like(self.residual_v_sum, np.nan),
                where=self.pixel_count > 0,
            ),
            "diffusion_residual_u_std_mps": np.where(
                self.pixel_count > 0,
                np.sqrt(
                    np.maximum(
                        np.divide(
                            self.residual_u_square,
                            self.pixel_count,
                            out=np.zeros_like(self.residual_u_square),
                            where=self.pixel_count > 0,
                        )
                        - np.divide(
                            self.residual_u_sum,
                            self.pixel_count,
                            out=np.zeros_like(self.residual_u_sum),
                            where=self.pixel_count > 0,
                        )
                        ** 2,
                        0,
                    )
                ),
                np.nan,
            ),
            "diffusion_residual_v_std_mps": np.where(
                self.pixel_count > 0,
                np.sqrt(
                    np.maximum(
                        np.divide(
                            self.residual_v_square,
                            self.pixel_count,
                            out=np.zeros_like(self.residual_v_square),
                            where=self.pixel_count > 0,
                        )
                        - np.divide(
                            self.residual_v_sum,
                            self.pixel_count,
                            out=np.zeros_like(self.residual_v_sum),
                            where=self.pixel_count > 0,
                        )
                        ** 2,
                        0,
                    )
                ),
                np.nan,
            ),
            "diffusion_residual_vector_mean_mps": np.divide(
                self.residual_norm_sum,
                self.pixel_count,
                out=np.full_like(self.residual_norm_sum, np.nan),
                where=self.pixel_count > 0,
            ),
            "diffusion_residual_vector_rmse_mps": np.sqrt(
                np.divide(
                    self.residual_norm_square,
                    self.pixel_count,
                    out=np.full_like(self.residual_norm_square, np.nan),
                    where=self.pixel_count > 0,
                )
            ),
        }


def _sample_metrics(
    prediction: np.ndarray,
    baseline: np.ndarray,
    target: np.ndarray,
    land: np.ndarray,
    index: int,
    timestamp: str,
) -> dict[str, Any]:
    speed = np.linalg.norm(target, axis=0)
    valid = (
        np.isfinite(target).all(axis=0)
        & np.isfinite(prediction).all(axis=0)
        & np.isfinite(baseline).all(axis=0)
    )
    sea_high = valid & (~land) & (speed >= 12.0)
    model_error = np.where(valid, np.square(prediction - target).sum(axis=0), 0.0)
    baseline_error = np.where(valid, np.square(baseline - target).sum(axis=0), 0.0)
    model_speed_error = np.where(valid, np.square(np.linalg.norm(prediction, axis=0) - speed), 0.0)
    baseline_speed_error = np.where(valid, np.square(np.linalg.norm(baseline, axis=0) - speed), 0.0)
    groups: dict[str, dict[str, float | int]] = {}

    def add_group(name: str, selection: np.ndarray) -> None:
        count = int(selection.sum())
        if not count:
            return
        groups[name] = {
            "count": count,
            "model_vector_sse": float(model_error[selection].sum(dtype=np.float64)),
            "baseline_vector_sse": float(baseline_error[selection].sum(dtype=np.float64)),
            "model_speed_sse": float(model_speed_error[selection].sum(dtype=np.float64)),
            "baseline_speed_sse": float(baseline_speed_error[selection].sum(dtype=np.float64)),
        }

    add_group("all", valid)
    add_group("land", valid & land)
    add_group("sea", valid & ~land)
    for lower, upper in _SPEED_BINS:
        key = f"speed_{int(lower)}_{int(upper)}" if math.isfinite(upper) else "speed_ge_12"
        speed_selection = valid & (speed >= lower) & (speed < upper)
        for region, region_selection in (
            ("all", valid),
            ("land", valid & land),
            ("sea", valid & ~land),
        ):
            add_group(f"{key}.{region}", speed_selection & region_selection)
    sea_high_count = int(sea_high.sum())
    sea_high_rmse = float(np.sqrt(model_error[sea_high].mean())) if sea_high_count else None
    return {
        "index": index,
        "timestamp": timestamp,
        "model_rmse": float(np.sqrt(model_error[valid].mean())) if valid.any() else float("nan"),
        "baseline_rmse": float(np.sqrt(baseline_error[valid].mean()))
        if valid.any()
        else float("nan"),
        "sea_high_wind_cells": sea_high_count,
        "sea_high_wind_rmse": sea_high_rmse,
        "groups": groups,
    }


def _plot_summary(metrics: dict[str, Any], output_dir: Path, source_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)
    axes = axes.ravel()
    regions = _REGIONS
    bin_keys = list(metrics["speed_bins"])
    x = np.arange(len(bin_keys))
    for region_index, region in enumerate(regions):
        model = [metrics["speed_bins"][key]["metrics"][region]["vector_rmse"] for key in bin_keys]
        baseline = [
            metrics["speed_bins"][key]["baseline_metrics"][region]["vector_rmse"]
            for key in bin_keys
        ]
        axes[0].plot(
            x,
            model,
            marker="o",
            label=f"Model {region}",
            color=("#1864ab", "#2b8a3e", "#c92a2a")[region_index],
        )
        axes[0].plot(
            x,
            baseline,
            marker="x",
            linestyle="--",
            alpha=0.7,
            label=f"Raw baseline {region}",
            color=("#1864ab", "#2b8a3e", "#c92a2a")[region_index],
        )
    axes[0].set_xticks(x, [key.replace("speed_", "").replace("_", "-") for key in bin_keys])
    axes[0].set_xlabel("Target wind-speed bin (m/s)")
    axes[0].set_ylabel("Vector RMSE (m/s)")
    axes[0].set_title("Model and raw baseline by target speed")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(fontsize=8, ncol=2)

    for region_index, region in enumerate(regions):
        model = [
            metrics["speed_bins"][key]["metrics"][region]["wind_speed_rmse"] for key in bin_keys
        ]
        baseline = [
            metrics["speed_bins"][key]["baseline_metrics"][region]["wind_speed_rmse"]
            for key in bin_keys
        ]
        color = ("#1864ab", "#2b8a3e", "#c92a2a")[region_index]
        axes[1].plot(x, model, marker="o", color=color, label=f"Model {region}")
        axes[1].plot(
            x,
            baseline,
            marker="x",
            linestyle="--",
            alpha=0.7,
            color=color,
            label=f"Raw baseline {region}",
        )
    axes[1].set_xticks(x, [key.replace("speed_", "").replace("_", "-") for key in bin_keys])
    axes[1].set_xlabel("Target wind-speed bin (m/s)")
    axes[1].set_ylabel("Wind-speed RMSE (m/s)")
    axes[1].set_title("Scalar wind-speed RMSE by target speed")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(fontsize=8, ncol=2)

    months = list(metrics["monthly"])
    for region_index, region in enumerate(regions):
        color = ("#1864ab", "#2b8a3e", "#c92a2a")[region_index]
        model = [metrics["monthly"][month]["metrics"][region]["vector_rmse"] for month in months]
        baseline = [
            metrics["monthly"][month]["baseline_metrics"][region]["vector_rmse"] for month in months
        ]
        axes[2].plot(months, model, marker="o", color=color, label=f"Model {region}")
        axes[2].plot(
            months,
            baseline,
            marker="x",
            linestyle="--",
            alpha=0.7,
            color=color,
            label=f"Raw baseline {region}",
        )
    axes[2].set_xlabel("Month")
    axes[2].set_ylabel("Vector RMSE (m/s)")
    axes[2].set_title("Monthly model and raw baseline")
    axes[2].tick_params(axis="x", rotation=45)
    axes[2].grid(True, alpha=0.25)
    axes[2].legend(fontsize=8, ncol=2)

    for region_index, region in enumerate(regions):
        fractions = [metrics["speed_bins"][key]["cell_fractions"][region] for key in bin_keys]
        axes[3].plot(
            x,
            fractions,
            marker="o",
            label=region,
            color=("#1864ab", "#2b8a3e", "#c92a2a")[region_index],
        )
    axes[3].set_xticks(x, [key.replace("speed_", "").replace("_", "-") for key in bin_keys])
    axes[3].set_xlabel("Target wind-speed bin (m/s)")
    axes[3].set_ylabel("Cell fraction")
    axes[3].set_title("Target speed-bin cell fractions")
    axes[3].grid(True, alpha=0.25)
    axes[3].legend()
    figure.suptitle(f"Deterministic evaluation summary\n{source_path.name}")
    for extension in ("png", "pdf"):
        figure.savefig(output_dir / f"deterministic_summary.{extension}", dpi=180)
    plt.close(figure)


def _plot_overall_comparison(metrics: dict[str, Any], output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)
    regions = _REGIONS
    positions = np.arange(len(regions))
    width = 0.34
    for axis, metric_key, title in (
        (axes[0], "vector_rmse", "Overall vector RMSE (m/s)"),
        (axes[1], "wind_speed_rmse", "Overall wind-speed RMSE (m/s)"),
    ):
        model = [metrics["metrics"][region][metric_key] for region in regions]
        baseline = [metrics["baseline_metrics"][region][metric_key] for region in regions]
        axis.bar(positions - width / 2, baseline, width, label="Raw baseline", color="#d9480f")
        axis.bar(positions + width / 2, model, width, label="Model", color="#1971c2")
        for index, (model_value, baseline_value) in enumerate(zip(model, baseline, strict=True)):
            change = (
                100.0 * (model_value - baseline_value) / baseline_value
                if baseline_value
                else float("nan")
            )
            axis.annotate(
                f"{change:+.1f}%",
                (positions[index] + width / 2, model_value),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontsize=9,
            )
        axis.set_xticks(positions, regions)
        axis.set_ylabel("m/s")
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
        axis.legend()
    figure.suptitle("Full-scope deterministic model and raw-baseline comparison")
    for extension in ("png", "pdf"):
        figure.savefig(output_dir / f"overall_region_comparison.{extension}", dpi=180)
    plt.close(figure)


def _plot_case(
    label: str,
    record: dict[str, Any],
    fields: dict[str, np.ndarray],
    latitude: np.ndarray,
    longitude: np.ndarray,
    output_dir: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    prediction, baseline, target, _land = (
        fields[key] for key in ("prediction", "baseline", "target", "land")
    )
    figure, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    vectors = ((target, "Target"), (baseline, "Raw baseline"), (prediction, "Model"))
    step = max(1, min(target.shape[-2:]) // 24)
    lon_grid, lat_grid = np.meshgrid(longitude, latitude)
    speed_max = max(float(np.linalg.norm(vector, axis=0).max()) for vector, _ in vectors)
    for axis, (vector, title) in zip(axes[0], vectors, strict=True):
        speed = np.linalg.norm(vector, axis=0)
        speed_mesh = axis.pcolormesh(
            longitude, latitude, speed, shading="auto", cmap="viridis", vmin=0, vmax=speed_max
        )
        axis.quiver(
            lon_grid[::step, ::step],
            lat_grid[::step, ::step],
            vector[0, ::step, ::step],
            vector[1, ::step, ::step],
            color="#202020",
            scale=100,
        )
        axis.set_title(title)
        axis.set_xlabel("Longitude")
        axis.set_ylabel("Latitude")
    figure.colorbar(speed_mesh, ax=axes[0].tolist(), label="Wind speed (m/s)", shrink=0.8)
    error_model = np.linalg.norm(prediction - target, axis=0)
    error_baseline = np.linalg.norm(baseline - target, axis=0)
    residual = target - prediction
    rasters = (
        (error_model, "Model vector error (m/s)"),
        (error_baseline, "Baseline vector error (m/s)"),
        (
            np.linalg.norm(residual, axis=0),
            "Diffusion training residual |target - prediction| (m/s)",
        ),
    )
    error_max = max(float(field.max()) for field, _ in rasters)
    for axis, (field, title) in zip(axes[1], rasters, strict=True):
        image = axis.pcolormesh(
            longitude, latitude, field, shading="auto", cmap="magma", vmin=0, vmax=error_max
        )
        axis.set_title(title)
        axis.set_xlabel("Longitude")
        axis.set_ylabel("Latitude")
    figure.colorbar(image, ax=axes[1].tolist(), label="Vector magnitude (m/s)", shrink=0.8)
    figure.suptitle(
        f"{label}: {record['timestamp']} | model vector RMSE={record['model_rmse']:.3f} m/s | "
        f"baseline={record['baseline_rmse']:.3f} m/s"
    )
    safe_label = label.replace("_", "-")
    for extension in ("png", "pdf"):
        figure.savefig(output_dir / f"case_{safe_label}.{extension}", dpi=180)
    plt.close(figure)


def _plot_grid_residuals(
    grid_arrays: dict[str, np.ndarray],
    latitude: np.ndarray,
    longitude: np.ndarray,
    output_dir: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fields = (
        (grid_arrays["diffusion_residual_u_mean_mps"], "Mean residual u (m/s)"),
        (grid_arrays["diffusion_residual_v_mean_mps"], "Mean residual v (m/s)"),
        (grid_arrays["diffusion_residual_vector_rmse_mps"], "Residual vector RMSE (m/s)"),
    )
    figure, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    for axis, (field, title) in zip(axes, fields, strict=True):
        image = axis.pcolormesh(
            longitude,
            latitude,
            field,
            shading="auto",
            cmap="RdBu_r" if "Mean residual" in title else "magma",
        )
        axis.set_title(title)
        axis.set_xlabel("Longitude")
        axis.set_ylabel("Latitude")
        figure.colorbar(image, ax=axis, label="m/s")
    figure.suptitle("Grid-wise diffusion training residual: target - deterministic prediction")
    for extension in ("png", "pdf"):
        figure.savefig(output_dir / f"diffusion_residual_grid.{extension}", dpi=180)
    plt.close(figure)


def _plot_grid_error_comparison(
    grid_arrays: dict[str, np.ndarray],
    latitude: np.ndarray,
    longitude: np.ndarray,
    output_dir: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model = grid_arrays["model_vector_rmse_mps"]
    baseline = grid_arrays["baseline_vector_rmse_mps"]
    difference = model - baseline
    maximum = float(np.nanmax(np.concatenate((model.ravel(), baseline.ravel()))))
    difference_limit = float(np.nanmax(np.abs(difference)))
    figure, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    fields = (
        (model, "Model vector RMSE (m/s)", "magma", 0, maximum),
        (baseline, "Raw baseline vector RMSE (m/s)", "magma", 0, maximum),
        (
            difference,
            "Model - raw baseline RMSE (m/s)",
            "RdBu_r",
            -difference_limit,
            difference_limit,
        ),
    )
    for axis, (field, title, cmap, minimum, maximum_value) in zip(axes, fields, strict=True):
        image = axis.pcolormesh(
            longitude, latitude, field, shading="auto", cmap=cmap, vmin=minimum, vmax=maximum_value
        )
        axis.set_title(title)
        axis.set_xlabel("Longitude")
        axis.set_ylabel("Latitude")
        figure.colorbar(image, ax=axis, label="m/s")
    figure.suptitle("Grid-wise pooled vector RMSE comparison")
    for extension in ("png", "pdf"):
        figure.savefig(output_dir / f"grid_error_comparison.{extension}", dpi=180)
    plt.close(figure)


def _plot_case_residual(
    label: str,
    target: np.ndarray,
    prediction: np.ndarray,
    latitude: np.ndarray,
    longitude: np.ndarray,
    output_dir: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    residual = target - prediction
    fields = (
        (residual[0], "Residual u: target - prediction (m/s)", "RdBu_r"),
        (residual[1], "Residual v: target - prediction (m/s)", "RdBu_r"),
        (np.linalg.norm(residual, axis=0), "Residual vector magnitude (m/s)", "magma"),
    )
    component_limit = float(np.nanmax(np.abs(residual[:2])))
    magnitude_limit = float(np.nanmax(fields[2][0]))
    figure, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    for axis, (field, title, cmap) in zip(axes, fields, strict=True):
        extent = component_limit if cmap == "RdBu_r" else magnitude_limit
        image = axis.pcolormesh(
            longitude,
            latitude,
            field,
            shading="auto",
            cmap=cmap,
            vmin=-extent if cmap == "RdBu_r" else 0,
            vmax=extent,
        )
        axis.set_title(title)
        axis.set_xlabel("Longitude")
        axis.set_ylabel("Latitude")
        figure.colorbar(image, ax=axis, label="m/s")
    figure.suptitle(f"{label}: physical deterministic residual")
    for extension in ("png", "pdf"):
        figure.savefig(output_dir / f"case_{label.replace('_', '-')}_residual.{extension}", dpi=180)
    plt.close(figure)


def visualize_deterministic(
    config: ProjectConfig,
    *,
    checkpoint: str | Path,
    metrics_json: str | Path,
    output_dir: str | Path,
    limit: int | None = None,
) -> dict[str, Path]:
    """Create summary figures, streaming grid statistics, and representative cases."""

    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive when provided.")
    metrics_path = Path(metrics_json).expanduser().resolve()
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if metrics.get("stage") != "deterministic" or metrics.get("split") != "test":
        raise ValueError("metrics_json must contain deterministic test-split evaluation metrics.")
    checkpoint_path = Path(checkpoint).expanduser().resolve()
    metrics_checkpoint = metrics.get("checkpoint")
    if not metrics_checkpoint or Path(metrics_checkpoint).expanduser().resolve() != checkpoint_path:
        raise ValueError("metrics_json checkpoint does not match the requested checkpoint.")
    destination = Path(output_dir).expanduser().resolve()
    figures_dir = destination / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    _plot_summary(metrics, figures_dir, metrics_path)
    _plot_overall_comparison(metrics, figures_dir)

    device = resolve_device("cuda")
    catalog = NetCDFCatalog(config)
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
    expected_grid = inference.payload["grid"]
    if list(catalog.shape) != expected_grid["shape"]:
        raise ValueError(
            f"Checkpoint grid {expected_grid['shape']} does not match data grid {catalog.shape}."
        )
    if not np.allclose(catalog.high_lat, expected_grid["latitude"].numpy()) or not np.allclose(
        catalog.high_lon, expected_grid["longitude"].numpy()
    ):
        raise ValueError("Checkpoint coordinates do not match source target coordinates.")
    dataset = UVDownscalerDataset(catalog, "test", inference.statistics)
    if limit is not None:
        dataset.times = dataset.times[:limit]
    selected_times = list(dataset.times)
    if not selected_times:
        raise ValueError("No samples selected for visualization.")
    if config.data.cache_high_res:
        catalog.ensure_high_res_cached(selected_times)
    batch_size = inference_loader_batch_size(config, "deterministic")
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    grid_sums = _GridSums(catalog.shape)
    sample_records: list[dict[str, Any]] = []
    pooled_sums: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    monthly_pooled_sums: dict[str, dict[str, dict[str, float]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(float))
    )
    residual_vector_sse = 0.0
    residual_vector_sum = 0.0
    residual_vector_max = 0.0
    residual_cell_count = 0
    offset = 0
    try:
        with torch.no_grad():
            for batch in loader:
                prediction = inference.deterministic_batch(batch)
                predictions = prediction.detach().cpu().numpy()
                targets = batch["raw_target"].numpy()
                baselines = batch["raw_baseline"].numpy()
                lands = batch["mask"].numpy()[:, 0] > 0.5
                for local_index in range(len(predictions)):
                    index = offset + local_index
                    grid_sums.add(
                        predictions[local_index], baselines[local_index], targets[local_index]
                    )
                    record = _sample_metrics(
                        predictions[local_index],
                        baselines[local_index],
                        targets[local_index],
                        lands[local_index],
                        index,
                        str(selected_times[index]),
                    )
                    sample_records.append(record)
                    month = str(selected_times[index])[:7]
                    for group, values in record["groups"].items():
                        sums = pooled_sums[group]
                        monthly_sums = monthly_pooled_sums[month][group]
                        for key, value in values.items():
                            sums[key] += float(value)
                            monthly_sums[key] += float(value)
                    residual_valid = (
                        np.isfinite(targets[local_index]).all(axis=0)
                        & np.isfinite(predictions[local_index]).all(axis=0)
                        & np.isfinite(baselines[local_index]).all(axis=0)
                    )
                    residual = np.where(
                        residual_valid[None], targets[local_index] - predictions[local_index], 0.0
                    )
                    residual_norm = np.linalg.norm(residual, axis=0)[residual_valid]
                    residual_vector_sse += float(np.square(residual_norm, dtype=np.float64).sum())
                    residual_vector_sum += float(residual_norm.sum(dtype=np.float64))
                    if residual_norm.size:
                        residual_vector_max = max(residual_vector_max, float(residual_norm.max()))
                    residual_cell_count += int(residual_valid.sum())
                offset += len(predictions)
    finally:
        close_worker_files(dataset)

    cases = select_representative_cases(sample_records)
    case_indices = {record["index"] for record in cases.values() if record is not None}
    case_fields: dict[int, dict[str, np.ndarray]] = {}
    if case_indices:
        case_dataset = UVDownscalerDataset(catalog, "test", inference.statistics)
        case_dataset.times = [selected_times[index] for index in sorted(case_indices)]
        case_loader = DataLoader(case_dataset, batch_size=1, shuffle=False, num_workers=0)
        try:
            with torch.no_grad():
                for batch_index, batch in enumerate(case_loader):
                    prediction = inference.deterministic_batch(batch)[0].cpu().numpy()
                    selected_index = sorted(case_indices)[batch_index]
                    case_fields[selected_index] = {
                        "prediction": prediction,
                        "baseline": batch["raw_baseline"][0].numpy(),
                        "target": batch["raw_target"][0].numpy(),
                        "land": batch["mask"][0, 0].numpy() > 0.5,
                    }
        finally:
            close_worker_files(case_dataset)
    for label, case_record in cases.items():
        if case_record is not None:
            _plot_case(
                label,
                case_record,
                case_fields[case_record["index"]],
                catalog.high_lat,
                catalog.high_lon,
                figures_dir,
            )
            _plot_case_residual(
                label,
                case_fields[case_record["index"]]["target"],
                case_fields[case_record["index"]]["prediction"],
                catalog.high_lat,
                catalog.high_lon,
                figures_dir,
            )

    grid_arrays = grid_sums.arrays()
    _plot_grid_residuals(grid_arrays, catalog.high_lat, catalog.high_lon, figures_dir)
    _plot_grid_error_comparison(grid_arrays, catalog.high_lat, catalog.high_lon, figures_dir)
    grid_path = destination / "grid_statistics.npz"
    np.savez_compressed(
        grid_path,
        latitude_deg_n=catalog.high_lat,
        longitude_deg_e=catalog.high_lon,
        **grid_arrays,
    )

    def summarize_pooled(groups: dict[str, dict[str, float]]) -> dict[str, Any]:
        rendered: dict[str, Any] = {}
        for group, sums in groups.items():
            count = int(sums["count"])
            rendered[group] = {
                "cell_count": count,
                "model_vector_rmse_mps": math.sqrt(sums["model_vector_sse"] / count),
                "baseline_vector_rmse_mps": math.sqrt(sums["baseline_vector_sse"] / count),
                "model_wind_speed_rmse_mps": math.sqrt(sums["model_speed_sse"] / count),
                "baseline_wind_speed_rmse_mps": math.sqrt(sums["baseline_speed_sse"] / count),
            }
        return rendered

    if len(selected_times) != metrics["samples"]:
        scope_status: bool | str = False
    elif metrics.get("selected_start") and metrics.get("selected_end"):
        scope_status = (
            str(selected_times[0]) == metrics["selected_start"]
            and str(selected_times[-1]) == metrics["selected_end"]
        )
    else:
        scope_status = "unknown"
    pooled_summary = summarize_pooled(pooled_sums)

    def compare_metric_group(
        source_model: dict[str, Any],
        source_baseline: dict[str, Any],
        inference_group: dict[str, Any],
    ) -> dict[str, Any]:
        comparison: dict[str, Any] = {}
        for metric_key, source_key, inference_key in (
            ("vector_rmse", "vector_rmse", "model_vector_rmse_mps"),
            ("wind_speed_rmse", "wind_speed_rmse", "model_wind_speed_rmse_mps"),
        ):
            source_value = source_model.get(source_key)
            baseline_value = source_baseline.get(source_key)
            inferred_value = inference_group[inference_key]
            inferred_baseline_value = inference_group[
                "baseline_vector_rmse_mps"
                if metric_key == "vector_rmse"
                else "baseline_wind_speed_rmse_mps"
            ]
            comparison[metric_key] = {
                "json_model_rmse_mps": source_value,
                "pooled_model_rmse_mps": inferred_value,
                "model_delta_mps": inferred_value - source_value
                if source_value is not None
                else None,
                "json_baseline_rmse_mps": baseline_value,
                "pooled_baseline_rmse_mps": inferred_baseline_value,
                "baseline_delta_mps": (
                    inferred_baseline_value - baseline_value if baseline_value is not None else None
                ),
            }
        return comparison

    source_comparison: dict[str, Any] = {}
    for region in _REGIONS:
        inference_region = pooled_summary.get(region)
        if inference_region is not None:
            source_comparison[region] = compare_metric_group(
                metrics["metrics"][region], metrics["baseline_metrics"][region], inference_region
            )
    source_speed_comparison: dict[str, Any] = {}
    for speed_bin, regions in metrics.get("speed_bins", {}).items():
        source_speed_comparison[speed_bin] = {}
        for region in _REGIONS:
            inferred_region = pooled_summary.get(f"{speed_bin}.{region}")
            if inferred_region is not None:
                source_speed_comparison[speed_bin][region] = compare_metric_group(
                    regions["metrics"][region], regions["baseline_metrics"][region], inferred_region
                )
    source_month_comparison: dict[str, Any] = {}
    for month, values in metrics.get("monthly", {}).items():
        source_month_comparison[month] = {}
        for region in _REGIONS:
            inferred_region = monthly_pooled_sums.get(month, {}).get(region)
            if inferred_region is not None:
                source_month_comparison[month][region] = compare_metric_group(
                    values["metrics"][region],
                    values["baseline_metrics"][region],
                    summarize_pooled({region: inferred_region})[region],
                )
        for speed_bin in metrics.get("speed_bins", {}):
            # Monthly JSON contains a speed_bins object under each monthly record.
            monthly_bin = values.get("speed_bins", {}).get(speed_bin)
            if monthly_bin is None:
                continue
            source_month_comparison[month][speed_bin] = {}
            for region in _REGIONS:
                inferred_region = monthly_pooled_sums.get(month, {}).get(f"{speed_bin}.{region}")
                if inferred_region is not None:
                    source_month_comparison[month][speed_bin][region] = compare_metric_group(
                        monthly_bin["metrics"][region],
                        monthly_bin["baseline_metrics"][region],
                        summarize_pooled({region: inferred_region})[region],
                    )

    metadata = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "checkpoint": str(Path(checkpoint).expanduser().resolve()),
        "metrics_json": str(metrics_path),
        "metrics_json_samples": metrics["samples"],
        "summary_scope": "full scope recorded by metrics_json; see metrics_json_samples",
        "summary_sample_range": {
            "start": metrics.get("selected_start"),
            "end": metrics.get("selected_end"),
            "source_has_explicit_range": bool(
                metrics.get("selected_start") and metrics.get("selected_end")
            ),
        },
        "inference_split": "test",
        "inference_samples": len(selected_times),
        "grid_statistics_samples": len(selected_times),
        "summary_matches_grid_sample_scope": scope_status,
        "inference_start": str(selected_times[0]),
        "inference_end": str(selected_times[-1]),
        "inference_limit": limit,
        "grid_shape": list(catalog.shape),
        "units": "m/s",
        "inference_summary": {
            "scope": "pooled from exactly the inference samples listed above",
            "regions_and_speed_bins": pooled_summary,
            "monthly_regions_and_speed_bins": {
                month: summarize_pooled(groups) for month, groups in monthly_pooled_sums.items()
            },
        },
        "source_json_pooled_comparison": {
            "scope_status": scope_status,
            "same_scope_comparison_valid": scope_status is True,
            "interpretation": (
                "same sample scope verified by count and time bounds"
                if scope_status is True
                else "values are shown, but equality is not claimed because the metric JSON lacks matching explicit time bounds or sample counts differ"
            ),
            "overall_region_deltas": source_comparison,
            "speed_bin_region_deltas": source_speed_comparison,
            "monthly_region_and_speed_bin_deltas": source_month_comparison,
        },
        "metric_definitions": {
            "grid_model_vector_rmse": "sqrt(mean((prediction_u-target_u)^2 + (prediction_v-target_v)^2)) over samples",
            "grid_baseline_vector_rmse": "sqrt(mean((raw_baseline_u-target_u)^2 + (raw_baseline_v-target_v)^2)) over samples",
            "diffusion_residual": "raw_target - deterministic_prediction in physical units; uncentered, matching the pre-centering diffusion target",
        },
        "diffusion_residual": {
            "count": residual_cell_count,
            "u_mean_mps": float(grid_sums.residual_u_sum.sum() / residual_cell_count),
            "v_mean_mps": float(grid_sums.residual_v_sum.sum() / residual_cell_count),
            "u_std_mps": float(
                np.sqrt(
                    max(
                        grid_sums.residual_u_square.sum() / residual_cell_count
                        - (grid_sums.residual_u_sum.sum() / residual_cell_count) ** 2,
                        0,
                    )
                )
            ),
            "v_std_mps": float(
                np.sqrt(
                    max(
                        grid_sums.residual_v_square.sum() / residual_cell_count
                        - (grid_sums.residual_v_sum.sum() / residual_cell_count) ** 2,
                        0,
                    )
                )
            ),
            "mean_mps": residual_vector_sum / residual_cell_count,
            "rmse_mps": math.sqrt(residual_vector_sse / residual_cell_count),
            "maximum_mps": residual_vector_max,
        },
        "case_selection": {
            "typical": "sample all-grid model vector RMSE closest to the median",
            "sea_high_wind": "largest count of sea cells with true speed >=12 m/s, then highest RMSE",
            "best_improvement": "largest positive baseline RMSE minus model RMSE; null when no sample improves",
            "model_degradation": "largest model RMSE above baseline RMSE; null when absent",
            "deduplication": "process in listed order and exclude already selected sample indices",
            "selected": cases,
        },
    }
    metadata_path = destination / "metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    summary_path = destination / "evaluation_summary.json"
    summary_path.write_text(metrics_path.read_text(encoding="utf-8"), encoding="utf-8")
    return {
        "metadata": metadata_path,
        "evaluation_summary": summary_path,
        "grid_statistics": grid_path,
        "figures": figures_dir,
    }
