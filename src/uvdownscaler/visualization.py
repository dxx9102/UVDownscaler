"""Deterministic and diffusion evaluation figures and fixed-case diagnostics."""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from uvdownscaler.checkpoint import load_checkpoint_payload
from uvdownscaler.config import ProjectConfig
from uvdownscaler.data import NetCDFCatalog, UVDownscalerDataset, close_worker_files
from uvdownscaler.evaluation import write_metrics
from uvdownscaler.inference import (
    WindInference,
    diffusion_batch_seed,
    inference_loader_batch_size,
    resolve_device,
)
from uvdownscaler.portable_paths import artifact_path

_REGIONS = ("all", "land", "sea")
_SPEED_BINS = ((0.0, 3.0), (3.0, 5.0), (5.0, 8.0), (8.0, 12.0), (12.0, math.inf))
_CASE_ORDER = ("typical", "sea_high_wind", "best_improvement", "model_degradation")
_DIFFUSION_SETTING_KEYS = (
    "sampler_steps",
    "ensemble_members",
    "member_chunk_size",
    "seed",
    "sigma_min",
    "sigma_max",
    "rho",
)


_CASE_LABEL_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_BASELINE_METRIC_TOLERANCE = {"rel_tol": 1.0e-6, "abs_tol": 1.0e-9}
_ERROR_COMPONENT_METRICS = (
    ("mae", "Mean absolute error (m/s)"),
    ("u_bias", "U bias (m/s)"),
    ("v_bias", "V bias (m/s)"),
    ("wind_direction_mae_deg", "Wind-direction MAE (degrees)"),
    ("wind_direction_rmse_deg", "Wind-direction RMSE (degrees)"),
)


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
        "checkpoint": artifact_path(checkpoint),
        "metrics_json": artifact_path(metrics_path),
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
    write_metrics(metrics, summary_path)
    return {
        "metadata": metadata_path,
        "evaluation_summary": summary_path,
        "grid_statistics": grid_path,
        "figures": figures_dir,
    }


def _read_json_mapping(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"{label} does not exist: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read {label} as JSON at {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain a JSON object: {path}")
    return value


def _normalize_case_timestamp(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or "T" not in value:
        raise ValueError(f"Case {label!r} timestamp must be an ISO timestamp with 'T'.")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        timestamp = np.datetime64(value, "s")
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Case {label!r} has an invalid ISO timestamp: {value!r}.") from exc
    if parsed.tzinfo is not None:
        raise ValueError(f"Case {label!r} timestamp must be timezone-naive: {value!r}.")
    if np.isnat(timestamp):
        raise ValueError(f"Case {label!r} timestamp is invalid: {value!r}.")
    return str(timestamp)


def load_fixed_cases(case_report: str | Path) -> tuple[Path, dict[str, Any], list[dict[str, Any]]]:
    """Load and validate the non-null cases recorded by a deterministic report."""

    report_dir = Path(case_report).expanduser().resolve()
    metadata_path = report_dir / "metadata.json"
    metadata = _read_json_mapping(metadata_path, "case report metadata")
    if metadata.get("inference_split") != "test":
        raise ValueError("Case report metadata must have inference_split='test'.")
    case_selection = metadata.get("case_selection")
    if not isinstance(case_selection, dict):
        raise ValueError("Case report metadata is missing case_selection.")
    selected = case_selection.get("selected")
    if not isinstance(selected, dict):
        raise ValueError("Case report metadata is missing case_selection.selected.")

    cases: list[dict[str, Any]] = []
    used_indices: set[int] = set()
    used_timestamps: set[str] = set()
    for label, value in selected.items():
        if value is None:
            continue
        if not isinstance(label, str) or not _CASE_LABEL_PATTERN.fullmatch(label):
            raise ValueError(
                f"Case label must use only letters, digits, '.', '_' or '-': {label!r}."
            )
        if not isinstance(value, dict):
            raise ValueError(f"Case {label!r} must be a JSON object or null.")
        index = value.get("index")
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise ValueError(f"Case {label!r} has an invalid original index: {index!r}.")
        timestamp = _normalize_case_timestamp(value.get("timestamp"), label=label)
        if index in used_indices:
            raise ValueError(f"Case original index {index} is duplicated.")
        if timestamp in used_timestamps:
            raise ValueError(f"Case timestamp {timestamp} is duplicated.")
        used_indices.add(index)
        used_timestamps.add(timestamp)
        cases.append({"label": label, "index": index, "timestamp": timestamp})
    if not cases:
        raise ValueError("Case report metadata contains no non-null selected cases.")
    return report_dir, metadata, cases


def _compare_baseline_values(left: Any, right: Any, path: str) -> None:
    if isinstance(left, dict) and isinstance(right, dict):
        if set(left) != set(right):
            raise ValueError(f"Baseline metric structure differs at {path}.")
        for key in left:
            _compare_baseline_values(left[key], right[key], f"{path}.{key}")
        return
    if left is None and right is None:
        return
    if isinstance(left, bool) or isinstance(right, bool):
        raise ValueError(f"Baseline metric at {path} must be numeric or null.")
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        if not math.isfinite(float(left)) or not math.isfinite(float(right)):
            raise ValueError(f"Baseline metric at {path} must be finite.")
        if not math.isclose(float(left), float(right), **_BASELINE_METRIC_TOLERANCE):
            raise ValueError(
                f"Baseline metrics differ at {path}: diffusion={left!r}, deterministic={right!r}."
            )
        return
    raise ValueError(f"Baseline metric at {path} has incompatible values.")


def _validate_diffusion_metrics_pair(
    diffusion_metrics: dict[str, Any],
    deterministic_metrics: dict[str, Any],
    case_report_metadata: dict[str, Any],
) -> None:
    if diffusion_metrics.get("stage") != "diffusion" or diffusion_metrics.get("split") != "test":
        raise ValueError("Diffusion metrics JSON must have stage='diffusion' and split='test'.")
    if (
        deterministic_metrics.get("stage") != "deterministic"
        or deterministic_metrics.get("split") != "test"
    ):
        raise ValueError(
            "Deterministic metrics JSON must have stage='deterministic' and split='test'."
        )
    diffusion_samples = diffusion_metrics.get("samples")
    deterministic_samples = deterministic_metrics.get("samples")
    if (
        isinstance(diffusion_samples, bool)
        or not isinstance(diffusion_samples, int)
        or diffusion_samples <= 0
    ):
        raise ValueError("Diffusion metrics JSON has an invalid sample count.")
    if diffusion_samples != deterministic_samples:
        raise ValueError(
            "Diffusion and deterministic metrics JSON sample counts differ: "
            f"{diffusion_samples} != {deterministic_samples!r}."
        )
    for key in ("metrics_json_samples", "inference_samples"):
        report_samples = case_report_metadata.get(key)
        if report_samples is None:
            continue
        if isinstance(report_samples, bool) or not isinstance(report_samples, int):
            raise ValueError(f"Case report metadata {key} must be an integer.")
        if report_samples != diffusion_samples:
            raise ValueError(
                f"Case report metadata {key} does not match diffusion metrics samples: "
                f"{report_samples} != {diffusion_samples}."
            )
    diffusion_baseline = diffusion_metrics.get("baseline_metrics")
    deterministic_baseline = deterministic_metrics.get("baseline_metrics")
    if not isinstance(diffusion_baseline, dict) or not isinstance(deterministic_baseline, dict):
        raise ValueError("Both metrics JSON files must contain baseline_metrics.")
    _compare_baseline_values(diffusion_baseline, deterministic_baseline, "baseline_metrics")


def _require_checkpoint_path(value: Any, *, field: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Checkpoint field {field} is missing or empty.")
    return Path(value).expanduser().resolve()


def _checkpoint_sampling_settings(payload: dict[str, Any]) -> dict[str, float | int]:
    if payload.get("stage") != "diffusion":
        raise ValueError("Checkpoint must be a diffusion-stage bundle.")
    config = payload.get("config")
    if not isinstance(config, dict) or not isinstance(config.get("diffusion"), dict):
        raise ValueError("Diffusion checkpoint does not embed config.diffusion.")
    diffusion_config = config["diffusion"]
    missing = [
        key
        for key in (*_DIFFUSION_SETTING_KEYS, "inference_batch_size")
        if key not in diffusion_config
    ]
    if missing:
        raise ValueError(
            "Diffusion checkpoint config is missing sampling settings: " + ", ".join(missing)
        )
    settings: dict[str, float | int] = {}
    for key in (*_DIFFUSION_SETTING_KEYS, "inference_batch_size"):
        value = diffusion_config[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Diffusion checkpoint setting {key} must be numeric.")
        settings[key] = value
    for key in (
        "sampler_steps",
        "ensemble_members",
        "member_chunk_size",
        "seed",
        "inference_batch_size",
    ):
        value = settings[key]
        if isinstance(value, float) and not value.is_integer():
            raise ValueError(f"Diffusion checkpoint setting {key} must be an integer.")
        settings[key] = int(value)
    if settings["sampler_steps"] < 2:
        raise ValueError("Diffusion checkpoint sampler_steps must be at least 2.")
    if settings["ensemble_members"] < 2:
        raise ValueError("Diffusion checkpoint ensemble_members must be at least 2.")
    if settings["member_chunk_size"] < 1 or settings["inference_batch_size"] < 1:
        raise ValueError("Diffusion checkpoint chunk and inference batch sizes must be positive.")
    if settings["seed"] < 0:
        raise ValueError("Diffusion checkpoint seed cannot be negative.")
    for key in ("sigma_min", "sigma_max", "rho"):
        value = float(settings[key])
        if not math.isfinite(value):
            raise ValueError(f"Diffusion checkpoint setting {key} must be finite.")
        settings[key] = value
    if settings["sigma_min"] <= 0 or settings["sigma_max"] <= settings["sigma_min"]:
        raise ValueError("Diffusion checkpoint requires 0 < sigma_min < sigma_max.")
    if settings["rho"] <= 0:
        raise ValueError("Diffusion checkpoint rho must be positive.")
    return settings


def _validate_diffusion_visualization_inputs(
    *,
    checkpoint_path: Path,
    deterministic_checkpoint_path: Path,
    case_report_metadata: dict[str, Any],
    diffusion_metrics: dict[str, Any],
    deterministic_metrics: dict[str, Any],
    checkpoint_payload: dict[str, Any],
) -> tuple[dict[str, float | int], Path]:
    _validate_diffusion_metrics_pair(diffusion_metrics, deterministic_metrics, case_report_metadata)
    metrics_diffusion_checkpoint = _require_checkpoint_path(
        diffusion_metrics.get("checkpoint"), field="diffusion metrics checkpoint"
    )
    if metrics_diffusion_checkpoint != checkpoint_path:
        raise ValueError(
            "Diffusion metrics checkpoint does not match the requested checkpoint: "
            f"{metrics_diffusion_checkpoint} != {checkpoint_path}."
        )

    settings = _checkpoint_sampling_settings(checkpoint_payload)
    metrics_members = diffusion_metrics.get("ensemble_members")
    if isinstance(metrics_members, bool) or not isinstance(metrics_members, int):
        raise ValueError("Diffusion metrics JSON has an invalid ensemble_members value.")
    if metrics_members != settings["ensemble_members"]:
        raise ValueError(
            "Diffusion metrics ensemble_members does not match checkpoint config.diffusion: "
            f"{metrics_members} != {settings['ensemble_members']}."
        )

    report_checkpoint = _require_checkpoint_path(
        case_report_metadata.get("checkpoint"), field="case report checkpoint"
    )
    deterministic_metrics_checkpoint = _require_checkpoint_path(
        deterministic_metrics.get("checkpoint"), field="deterministic metrics checkpoint"
    )
    embedded_config = checkpoint_payload.get("config")
    if not isinstance(embedded_config, dict) or not isinstance(
        embedded_config.get("training"), dict
    ):
        raise ValueError("Diffusion checkpoint does not embed config.training.")
    embedded_deterministic_checkpoint = _require_checkpoint_path(
        embedded_config["training"].get("deterministic_checkpoint"),
        field="checkpoint config.training.deterministic_checkpoint",
    )
    if deterministic_checkpoint_path != report_checkpoint:
        raise ValueError(
            "Deterministic metrics checkpoint does not match case report metadata: "
            f"{deterministic_checkpoint_path} != {report_checkpoint}."
        )
    if embedded_deterministic_checkpoint != report_checkpoint:
        raise ValueError(
            "Diffusion checkpoint embedded deterministic checkpoint does not match case report: "
            f"{embedded_deterministic_checkpoint} != {report_checkpoint}."
        )
    if deterministic_metrics_checkpoint != report_checkpoint:
        raise ValueError(
            "Deterministic metrics checkpoint does not match the case report checkpoint: "
            f"{deterministic_metrics_checkpoint} != {report_checkpoint}."
        )
    return settings, report_checkpoint


def _validate_case_test_indices(
    cases: list[dict[str, Any]], test_times: list[np.datetime64]
) -> None:
    for case in cases:
        index = case["index"]
        if index >= len(test_times):
            raise ValueError(
                f"Case {case['label']!r} original index {index} is outside the test split "
                f"with {len(test_times)} samples."
            )
        current_timestamp = str(test_times[index])
        if current_timestamp != case["timestamp"]:
            raise ValueError(
                f"Case {case['label']!r} timestamp {case['timestamp']} does not match "
                f"test split index {index}: {current_timestamp}."
            )


def _finite_metric(metrics: dict[str, Any], path: tuple[str, ...], source: str) -> float:
    value: Any = metrics
    for part in path:
        if not isinstance(value, dict) or part not in value:
            raise ValueError(f"{source} is missing {'.'.join(path)}.")
        value = value[part]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{source} value {'.'.join(path)} must be a finite number.")
    return float(value)


def _optional_finite_metric(
    metrics: dict[str, Any], path: tuple[str, ...], source: str
) -> float | None:
    value: Any = metrics
    for part in path:
        if not isinstance(value, dict) or part not in value:
            raise ValueError(f"{source} is missing {'.'.join(path)}.")
        value = value[part]
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{source} value {'.'.join(path)} must be finite or null.")
    return float(value)


def _metric_number(
    metrics: dict[str, Any], region: str, key: str, *, source: str = "Metrics JSON"
) -> float:
    return _finite_metric(metrics, ("metrics", region, key), source)


def _baseline_number(
    metrics: dict[str, Any], region: str, key: str, *, source: str = "Metrics JSON"
) -> float:
    return _finite_metric(metrics, ("baseline_metrics", region, key), source)


def _validate_diffusion_aggregate_metrics(
    diffusion_metrics: dict[str, Any], deterministic_metrics: dict[str, Any]
) -> None:
    for region in _REGIONS:
        for key in ("vector_rmse", "wind_speed_rmse"):
            _metric_number(diffusion_metrics, region, key, source="Diffusion metrics JSON")
            _metric_number(deterministic_metrics, region, key, source="Deterministic metrics JSON")
            _baseline_number(diffusion_metrics, region, key, source="Diffusion metrics JSON")
        for key, _ in _ERROR_COMPONENT_METRICS:
            _metric_number(diffusion_metrics, region, key, source="Diffusion metrics JSON")
            _metric_number(deterministic_metrics, region, key, source="Deterministic metrics JSON")
            _baseline_number(diffusion_metrics, region, key, source="Diffusion metrics JSON")
        for key in ("fair_crps", "spread", "spread_skill"):
            _metric_number(diffusion_metrics, region, key, source="Diffusion metrics JSON")
        _optional_finite_metric(
            diffusion_metrics,
            ("metrics", region, "spread_skill_correlation"),
            "Diffusion metrics JSON",
        )

    speed_bins = diffusion_metrics.get("speed_bins")
    if not isinstance(speed_bins, dict) or not speed_bins:
        raise ValueError("Diffusion metrics JSON is missing speed_bins.")
    for bin_key in speed_bins:
        for key in ("vector_rmse", "wind_speed_rmse"):
            _finite_metric(
                diffusion_metrics,
                ("speed_bins", bin_key, "metrics", "all", key),
                "Diffusion metrics JSON",
            )
            _finite_metric(
                deterministic_metrics,
                ("speed_bins", bin_key, "metrics", "all", key),
                "Deterministic metrics JSON",
            )
            _finite_metric(
                diffusion_metrics,
                ("speed_bins", bin_key, "baseline_metrics", "all", key),
                "Diffusion metrics JSON",
            )
        for region in _REGIONS:
            for key in (
                "vector_squared_error_shares",
                "baseline_vector_squared_error_shares",
            ):
                _finite_metric(
                    diffusion_metrics,
                    ("speed_bins", bin_key, key, region),
                    "Diffusion metrics JSON",
                )
            _finite_metric(
                deterministic_metrics,
                ("speed_bins", bin_key, "vector_squared_error_shares", region),
                "Deterministic metrics JSON",
            )

    monthly = diffusion_metrics.get("monthly")
    if not isinstance(monthly, dict) or not monthly:
        raise ValueError("Diffusion metrics JSON is missing monthly metrics.")
    for month in monthly:
        for region in _REGIONS:
            _finite_metric(
                diffusion_metrics,
                ("monthly", month, "metrics", region, "vector_rmse"),
                "Diffusion metrics JSON",
            )
            _finite_metric(
                deterministic_metrics,
                ("monthly", month, "metrics", region, "vector_rmse"),
                "Deterministic metrics JSON",
            )
            _finite_metric(
                diffusion_metrics,
                ("monthly", month, "baseline_metrics", region, "vector_rmse"),
                "Diffusion metrics JSON",
            )


def _plot_diffusion_aggregates(
    diffusion_metrics: dict[str, Any],
    deterministic_metrics: dict[str, Any],
    output_dir: Path,
) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _validate_diffusion_aggregate_metrics(diffusion_metrics, deterministic_metrics)
    colors = {"diffusion": "#1971c2", "deterministic": "#2b8a3e", "baseline": "#d9480f"}
    outputs: list[Path] = []

    figure, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    positions = np.arange(len(_REGIONS))
    width = 0.25
    for axis, metric_key, title in (
        (axes[0], "vector_rmse", "Overall vector RMSE (m/s)"),
        (axes[1], "wind_speed_rmse", "Overall wind-speed RMSE (m/s)"),
    ):
        diffusion = [
            _metric_number(diffusion_metrics, region, metric_key, source="Diffusion metrics JSON")
            for region in _REGIONS
        ]
        deterministic = [
            _metric_number(
                deterministic_metrics, region, metric_key, source="Deterministic metrics JSON"
            )
            for region in _REGIONS
        ]
        baseline = [
            _baseline_number(diffusion_metrics, region, metric_key, source="Diffusion metrics JSON")
            for region in _REGIONS
        ]
        axis.bar(positions - width, diffusion, width, label="Diffusion", color=colors["diffusion"])
        axis.bar(
            positions,
            deterministic,
            width,
            label="Deterministic",
            color=colors["deterministic"],
        )
        axis.bar(
            positions + width,
            baseline,
            width,
            label="Raw baseline",
            color=colors["baseline"],
        )
        axis.set_xticks(positions, _REGIONS)
        axis.set_ylabel("m/s")
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
        axis.legend()
    figure.suptitle("Full-test JSON metrics: diffusion, deterministic and raw baseline")
    for extension in ("png", "pdf"):
        path = output_dir / f"aggregate_overall_region.{extension}"
        figure.savefig(path, dpi=180)
        outputs.append(path)
    plt.close(figure)

    figure, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    flat_axes = axes.ravel()
    for axis, (metric_key, title) in zip(flat_axes, _ERROR_COMPONENT_METRICS, strict=False):
        diffusion = [
            _metric_number(diffusion_metrics, region, metric_key, source="Diffusion metrics JSON")
            for region in _REGIONS
        ]
        deterministic = [
            _metric_number(
                deterministic_metrics, region, metric_key, source="Deterministic metrics JSON"
            )
            for region in _REGIONS
        ]
        baseline = [
            _baseline_number(diffusion_metrics, region, metric_key, source="Diffusion metrics JSON")
            for region in _REGIONS
        ]
        axis.bar(positions - width, diffusion, width, label="Diffusion", color=colors["diffusion"])
        axis.bar(
            positions,
            deterministic,
            width,
            label="Deterministic",
            color=colors["deterministic"],
        )
        axis.bar(
            positions + width,
            baseline,
            width,
            label="Raw baseline",
            color=colors["baseline"],
        )
        axis.axhline(0.0, color="#343a40", linewidth=0.8)
        axis.set_xticks(positions, _REGIONS)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
        axis.legend(fontsize=8)
    flat_axes[-1].axis("off")
    figure.suptitle("Full-test error components: diffusion, deterministic and raw baseline")
    for extension in ("png", "pdf"):
        path = output_dir / f"aggregate_error_components.{extension}"
        figure.savefig(path, dpi=180)
        outputs.append(path)
    plt.close(figure)

    bin_keys = list(diffusion_metrics.get("speed_bins", {}))
    if not bin_keys:
        raise ValueError("Diffusion metrics JSON is missing speed_bins.")
    x = np.arange(len(bin_keys))
    figure, axes = plt.subplots(2, 2, figsize=(15, 9), constrained_layout=True)
    for axis, metric_key, title in (
        (axes[0, 0], "vector_rmse", "Vector RMSE by true-speed bin"),
        (axes[0, 1], "wind_speed_rmse", "Wind-speed RMSE by true-speed bin"),
    ):
        for name, metrics, color, source in (
            ("Diffusion", diffusion_metrics, colors["diffusion"], "Diffusion metrics JSON"),
            (
                "Deterministic",
                deterministic_metrics,
                colors["deterministic"],
                "Deterministic metrics JSON",
            ),
        ):
            values = [
                _finite_metric(
                    metrics,
                    ("speed_bins", key, "metrics", "all", metric_key),
                    source,
                )
                for key in bin_keys
            ]
            axis.plot(x, values, marker="o", label=name, color=color)
        baseline = [
            _finite_metric(
                diffusion_metrics,
                ("speed_bins", key, "baseline_metrics", "all", metric_key),
                "Diffusion metrics JSON",
            )
            for key in bin_keys
        ]
        axis.plot(
            x, baseline, marker="x", linestyle="--", label="Raw baseline", color=colors["baseline"]
        )
        axis.set_xticks(x, [key.replace("speed_", "").replace("_", "-") for key in bin_keys])
        axis.set_xlabel("True wind-speed bin (m/s)")
        axis.set_ylabel("RMSE (m/s)")
        axis.set_title(title)
        axis.grid(True, alpha=0.25)
        axis.legend(fontsize=8)
    for region_index, region in enumerate(_REGIONS):
        diffusion_shares = [
            _finite_metric(
                diffusion_metrics,
                ("speed_bins", key, "vector_squared_error_shares", region),
                "Diffusion metrics JSON",
            )
            for key in bin_keys
        ]
        deterministic_shares = [
            _finite_metric(
                deterministic_metrics,
                ("speed_bins", key, "vector_squared_error_shares", region),
                "Deterministic metrics JSON",
            )
            for key in bin_keys
        ]
        axes[1, 0].plot(
            x,
            diffusion_shares,
            marker="o",
            color=("#1971c2", "#2b8a3e", "#c92a2a")[region_index],
            label=f"Diffusion {region}",
        )
        axes[1, 0].plot(
            x,
            deterministic_shares,
            marker="x",
            linestyle="--",
            color=("#1971c2", "#2b8a3e", "#c92a2a")[region_index],
            alpha=0.65,
            label=f"Deterministic {region}",
        )
        baseline_shares = [
            _finite_metric(
                diffusion_metrics,
                ("speed_bins", key, "baseline_vector_squared_error_shares", region),
                "Diffusion metrics JSON",
            )
            for key in bin_keys
        ]
        axes[1, 1].plot(
            x,
            baseline_shares,
            marker="o",
            color=("#1971c2", "#2b8a3e", "#c92a2a")[region_index],
            label=region,
        )
    for axis, title in (
        (axes[1, 0], "Vector squared-error shares: diffusion vs deterministic"),
        (axes[1, 1], "Raw-baseline vector squared-error shares"),
    ):
        axis.set_xticks(x, [key.replace("speed_", "").replace("_", "-") for key in bin_keys])
        axis.set_xlabel("True wind-speed bin (m/s)")
        axis.set_ylabel("Share of regional squared error")
        axis.set_title(title)
        axis.grid(True, alpha=0.25)
        axis.legend(fontsize=7, ncol=2)
    figure.suptitle("JSON-only speed-bin errors and error-share diagnostics")
    for extension in ("png", "pdf"):
        path = output_dir / f"aggregate_speed_bins.{extension}"
        figure.savefig(path, dpi=180)
        outputs.append(path)
    plt.close(figure)

    months = list(diffusion_metrics.get("monthly", {}))
    if not months:
        raise ValueError("Diffusion metrics JSON is missing monthly metrics.")
    figure, axes = plt.subplots(1, 3, figsize=(17, 5), constrained_layout=True)
    for axis, region in zip(axes, _REGIONS, strict=True):
        diffusion = [
            _finite_metric(
                diffusion_metrics,
                ("monthly", month, "metrics", region, "vector_rmse"),
                "Diffusion metrics JSON",
            )
            for month in months
        ]
        deterministic = [
            _finite_metric(
                deterministic_metrics,
                ("monthly", month, "metrics", region, "vector_rmse"),
                "Deterministic metrics JSON",
            )
            for month in months
        ]
        baseline = [
            _finite_metric(
                diffusion_metrics,
                ("monthly", month, "baseline_metrics", region, "vector_rmse"),
                "Diffusion metrics JSON",
            )
            for month in months
        ]
        axis.plot(months, diffusion, marker="o", label="Diffusion", color=colors["diffusion"])
        axis.plot(
            months,
            deterministic,
            marker="s",
            label="Deterministic",
            color=colors["deterministic"],
        )
        axis.plot(
            months,
            baseline,
            marker="x",
            linestyle="--",
            label="Raw baseline",
            color=colors["baseline"],
        )
        axis.set_title(f"Monthly vector RMSE: {region}")
        axis.set_ylabel("m/s")
        axis.tick_params(axis="x", rotation=45)
        axis.grid(True, alpha=0.25)
        axis.legend(fontsize=8)
    figure.suptitle("Full-test monthly vector RMSE from evaluation JSON")
    for extension in ("png", "pdf"):
        path = output_dir / f"aggregate_monthly.{extension}"
        figure.savefig(path, dpi=180)
        outputs.append(path)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    positions = np.arange(len(_REGIONS))
    width = 0.34
    fair_crps = [
        _metric_number(diffusion_metrics, region, "fair_crps", source="Diffusion metrics JSON")
        for region in _REGIONS
    ]
    spread = [
        _metric_number(diffusion_metrics, region, "spread", source="Diffusion metrics JSON")
        for region in _REGIONS
    ]
    vector_rmse = [
        _metric_number(diffusion_metrics, region, "vector_rmse", source="Diffusion metrics JSON")
        for region in _REGIONS
    ]
    axes[0].bar(positions - width / 2, fair_crps, width, label="Fair CRPS", color="#5f3dc4")
    axes[0].bar(positions + width / 2, spread, width, label="Spread", color="#0c8599")
    axes[0].plot(positions, vector_rmse, marker="o", color="#c92a2a", label="Vector RMSE")
    axes[0].set_xticks(positions, _REGIONS)
    axes[0].set_ylabel("m/s")
    axes[0].set_title("Ensemble score and spread")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend()
    spread_skill = [
        _metric_number(diffusion_metrics, region, "spread_skill", source="Diffusion metrics JSON")
        for region in _REGIONS
    ]
    correlation = [
        _optional_finite_metric(
            diffusion_metrics,
            ("metrics", region, "spread_skill_correlation"),
            "Diffusion metrics JSON",
        )
        for region in _REGIONS
    ]
    axes[1].bar(positions - width / 2, spread_skill, width, label="Spread/skill", color="#0c8599")
    correlation_positions = [index for index, value in enumerate(correlation) if value is not None]
    correlation_values = [value for value in correlation if value is not None]
    axes[1].bar(
        positions[correlation_positions] + width / 2,
        correlation_values,
        width,
        label="Spread-skill correlation",
        color="#e8590c",
    )
    axes[1].axhline(1.0, color="#343a40", linestyle=":", linewidth=1)
    axes[1].set_xticks(positions, _REGIONS)
    axes[1].set_title("Ensemble calibration diagnostics")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend()
    figure.suptitle("Diffusion ensemble diagnostics from evaluation JSON")
    for extension in ("png", "pdf"):
        path = output_dir / f"aggregate_ensemble_diagnostics.{extension}"
        figure.savefig(path, dpi=180)
        outputs.append(path)
    plt.close(figure)
    return outputs


def _validate_period_metric_pair(
    diffusion_metrics: dict[str, Any], deterministic_metrics: dict[str, Any]
) -> tuple[str, ...]:
    if diffusion_metrics.get("stage") != "diffusion" or diffusion_metrics.get("split") != "period":
        raise ValueError("Diffusion metrics JSON must have stage='diffusion' and split='period'.")
    if (
        deterministic_metrics.get("stage") != "deterministic"
        or deterministic_metrics.get("split") != "period"
    ):
        raise ValueError(
            "Deterministic metrics JSON must have stage='deterministic' and split='period'."
        )
    diffusion_period = diffusion_metrics.get("period")
    deterministic_period = deterministic_metrics.get("period")
    if not isinstance(diffusion_period, dict) or not isinstance(deterministic_period, dict):
        raise ValueError("Both period metrics JSONs must contain period metadata.")
    if diffusion_period != deterministic_period:
        raise ValueError(
            "Diffusion and deterministic metrics JSONs describe different periods: "
            f"{diffusion_period!r} != {deterministic_period!r}."
        )
    diffusion_samples = diffusion_metrics.get("samples")
    deterministic_samples = deterministic_metrics.get("samples")
    if (
        isinstance(diffusion_samples, bool)
        or not isinstance(diffusion_samples, int)
        or diffusion_samples <= 0
    ):
        raise ValueError("Diffusion metrics JSON has an invalid sample count.")
    if diffusion_samples != deterministic_samples:
        raise ValueError(
            "Diffusion and deterministic metrics JSON sample counts differ: "
            f"{diffusion_samples} != {deterministic_samples!r}."
        )
    diffusion_monthly = diffusion_metrics.get("monthly")
    deterministic_monthly = deterministic_metrics.get("monthly")
    if not isinstance(diffusion_monthly, dict) or not isinstance(deterministic_monthly, dict):
        raise ValueError("Both period metrics JSONs must contain monthly metrics.")
    if set(diffusion_monthly) != set(deterministic_monthly):
        raise ValueError("Diffusion and deterministic metrics JSON months differ.")
    months = tuple(sorted(diffusion_monthly))
    for month in months:
        left = diffusion_monthly[month]
        right = deterministic_monthly[month]
        if not isinstance(left, dict) or not isinstance(right, dict):
            raise ValueError(f"Monthly metrics for {month} are malformed.")
        if left.get("samples") != right.get("samples"):
            raise ValueError(f"Monthly sample counts differ for {month}.")
        _compare_baseline_values(
            left.get("baseline_metrics"),
            right.get("baseline_metrics"),
            f"monthly.{month}.baseline_metrics",
        )
    _compare_baseline_values(
        diffusion_metrics.get("baseline_metrics"),
        deterministic_metrics.get("baseline_metrics"),
        "baseline_metrics",
    )
    _validate_period_metric_regions(
        diffusion_metrics.get("metrics"), "diffusion metrics", "metrics"
    )
    _validate_period_metric_regions(
        deterministic_metrics.get("metrics"), "deterministic metrics", "metrics"
    )
    _validate_period_metric_regions(
        diffusion_metrics.get("baseline_metrics"), "diffusion baseline metrics", "baseline_metrics"
    )
    for month in months:
        _validate_period_metric_regions(
            diffusion_monthly[month].get("metrics"),
            f"diffusion monthly metrics for {month}",
            "metrics",
        )
        _validate_period_metric_regions(
            deterministic_monthly[month].get("metrics"),
            f"deterministic monthly metrics for {month}",
            "metrics",
        )
        _validate_period_metric_regions(
            diffusion_monthly[month].get("baseline_metrics"),
            f"diffusion monthly baseline metrics for {month}",
            "baseline_metrics",
        )
    return months


def _validate_period_metric_regions(value: Any, label: str, path: str) -> None:
    if not isinstance(value, dict):
        raise ValueError(f"{label} is missing {path}.")
    for region in _REGIONS:
        region_values = value.get(region)
        if not isinstance(region_values, dict):
            raise ValueError(f"{label} is missing {path}.{region}.")
        for metric in (
            "wind_speed_rmse",
            "wind_direction_mae_deg",
            "wind_direction_rmse_deg",
        ):
            if metric not in region_values:
                raise ValueError(f"{label} is missing {path}.{region}.{metric}.")
            metric_value = region_values[metric]
            if metric_value is None:
                continue
            if (
                isinstance(metric_value, bool)
                or not isinstance(metric_value, (int, float))
                or not math.isfinite(metric_value)
            ):
                raise ValueError(f"{label} value {path}.{region}.{metric} must be finite or null.")


def _period_metric_value(
    diffusion_metrics: dict[str, Any],
    deterministic_metrics: dict[str, Any],
    model: str,
    region: str,
    metric: str,
    *,
    month: str | None = None,
) -> float:
    if model == "baseline":
        values = (
            diffusion_metrics["baseline_metrics"]
            if month is None
            else diffusion_metrics["monthly"][month]["baseline_metrics"]
        )
    elif model == "deterministic":
        values = (
            deterministic_metrics["metrics"]
            if month is None
            else deterministic_metrics["monthly"][month]["metrics"]
        )
    elif model == "diffusion":
        values = (
            diffusion_metrics["metrics"]
            if month is None
            else diffusion_metrics["monthly"][month]["metrics"]
        )
    else:
        raise ValueError(f"Unknown period model: {model!r}.")
    value = values.get(region, {}).get(metric)
    if value is None:
        return math.nan
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(
            f"Period metric {model}.{region}.{metric} must be finite or null, received {value!r}."
        )
    return float(value)


def _period_title(metrics: dict[str, Any]) -> str:
    period = metrics["period"]
    return f"{period['start'][:10]} to {period['end'][:10]} (end exclusive)"


def _period_model_series() -> tuple[tuple[str, str, str], ...]:
    return (
        ("baseline", "Bilinear baseline", "#d9480f"),
        ("deterministic", "D1 deterministic", "#2b8a3e"),
        ("diffusion", "Diffusion land/sea", "#1971c2"),
    )


def plot_period_metrics(
    diffusion_metrics: dict[str, Any],
    deterministic_metrics: dict[str, Any],
    output_dir: str | Path,
) -> list[Path]:
    """Plot regional bars and monthly lines for wind speed and direction."""

    months = _validate_period_metric_pair(diffusion_metrics, deterministic_metrics)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    models = _period_model_series()
    period_title = _period_title(diffusion_metrics)

    figure, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    positions = np.arange(len(_REGIONS))
    width = 0.25
    bar_metrics = (
        ("wind_speed_rmse", "Wind speed RMSE (m/s)", "Regional wind-speed RMSE"),
        ("wind_direction_mae_deg", "Wind direction MAE (deg)", "Regional wind-direction MAE"),
        ("wind_direction_rmse_deg", "Wind direction RMSE (deg)", "Regional wind-direction RMSE"),
    )
    for axis, (metric_key, ylabel, title) in zip(axes, bar_metrics, strict=True):
        finite_values: list[float] = []
        for model_index, (model, label, color) in enumerate(models):
            values = np.asarray(
                [
                    _period_metric_value(
                        diffusion_metrics, deterministic_metrics, model, region, metric_key
                    )
                    for region in _REGIONS
                ],
                dtype=np.float64,
            )
            bars = axis.bar(
                positions + (model_index - 1) * width,
                values,
                width,
                label=label,
                color=color,
            )
            finite_values.extend(value for value in values if math.isfinite(float(value)))
            for bar, value in zip(bars, values, strict=True):
                if not math.isfinite(float(value)):
                    continue
                axis.annotate(
                    f"{float(value):.3f}",
                    (bar.get_x() + bar.get_width() / 2.0, float(value)),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                )
        axis.set_xticks(positions, ("All", "Land", "Sea"))
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
        maximum = max(finite_values, default=1.0)
        axis.set_ylim(0.0, maximum * 1.18 if maximum > 0.0 else 1.0)
    axes[0].legend(fontsize=8)
    figure.suptitle(f"Regional wind metrics: {period_title}")
    for extension in ("png", "pdf"):
        path = destination / f"regional_wind_metrics_comparison.{extension}"
        figure.savefig(path, dpi=180)
        outputs.append(path)
    plt.close(figure)

    figure, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    for axis, region in zip(axes, _REGIONS, strict=True):
        for model, label, color in models:
            monthly_values = [
                _period_metric_value(
                    diffusion_metrics,
                    deterministic_metrics,
                    model,
                    region,
                    "wind_speed_rmse",
                    month=month,
                )
                for month in months
            ]
            axis.plot(months, monthly_values, marker="o", label=label, color=color)
        axis.set_title(f"Monthly wind-speed RMSE: {region.title()}")
        axis.set_ylabel("m/s")
        axis.grid(True, alpha=0.25)
        axis.tick_params(axis="x", rotation=30)
    axes[0].legend(fontsize=8)
    figure.suptitle(f"Monthly wind-speed comparison: {period_title}")
    for extension in ("png", "pdf"):
        path = destination / f"monthly_wind_speed_comparison.{extension}"
        figure.savefig(path, dpi=180)
        outputs.append(path)
    plt.close(figure)

    figure, axes = plt.subplots(2, 3, figsize=(15, 8.5), constrained_layout=True)
    direction_rows = (
        ("wind_direction_mae_deg", "Wind direction MAE (deg)", "MAE"),
        ("wind_direction_rmse_deg", "Wind direction RMSE (deg)", "RMSE"),
    )
    for row, (metric_key, ylabel, row_label) in enumerate(direction_rows):
        for column, region in enumerate(_REGIONS):
            axis = axes[row, column]
            for model, label, color in models:
                monthly_values = [
                    _period_metric_value(
                        diffusion_metrics,
                        deterministic_metrics,
                        model,
                        region,
                        metric_key,
                        month=month,
                    )
                    for month in months
                ]
                axis.plot(months, monthly_values, marker="o", label=label, color=color)
            axis.set_title(f"Monthly direction {row_label}: {region.title()}")
            axis.set_ylabel(ylabel)
            axis.grid(True, alpha=0.25)
            axis.tick_params(axis="x", rotation=30)
    axes[0, 0].legend(fontsize=8)
    figure.suptitle(f"Monthly wind-direction comparison: {period_title}")
    for extension in ("png", "pdf"):
        path = destination / f"monthly_wind_direction_comparison.{extension}"
        figure.savefig(path, dpi=180)
        outputs.append(path)
    plt.close(figure)
    return outputs


def _case_rmse(
    prediction: np.ndarray,
    target: np.ndarray,
    *,
    valid: np.ndarray,
) -> float:
    if not valid.any():
        raise ValueError("Selected case has no finite target, baseline and prediction cells.")
    squared_error = np.square(prediction - target, dtype=np.float64).sum(axis=0)
    return float(np.sqrt(squared_error[valid].mean(dtype=np.float64)))


def _plot_diffusion_case(
    case: dict[str, Any],
    target: np.ndarray,
    baseline: np.ndarray,
    deterministic_prediction: np.ndarray,
    diffusion_mean: np.ndarray,
    latitude: np.ndarray,
    longitude: np.ndarray,
    output_dir: Path,
) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    vectors = (
        (target, "Target"),
        (baseline, "Raw baseline"),
        (diffusion_mean, "Diffusion ensemble mean"),
    )
    finite_speeds = [
        np.linalg.norm(vector, axis=0)[np.isfinite(vector).all(axis=0)] for vector, _ in vectors
    ]
    speed_max = max((float(values.max()) for values in finite_speeds if values.size), default=1.0)
    speed_max = speed_max if speed_max > 0 else 1.0
    step = max(1, min(target.shape[-2:]) // 24)
    lon_grid, lat_grid = np.meshgrid(longitude, latitude)
    for axis, (vector, title) in zip(axes[0], vectors, strict=True):
        speed = np.linalg.norm(vector, axis=0)
        mesh = axis.pcolormesh(
            longitude, latitude, speed, shading="auto", cmap="viridis", vmin=0, vmax=speed_max
        )
        axis.quiver(
            lon_grid[::step, ::step],
            lat_grid[::step, ::step],
            vector[0, ::step, ::step],
            vector[1, ::step, ::step],
            color="#202020",
        )
        axis.set_title(title)
        axis.set_xlabel("Longitude")
        axis.set_ylabel("Latitude")
        figure.colorbar(mesh, ax=axis, label="Wind speed (m/s)", shrink=0.8)

    diffusion_error = np.linalg.norm(diffusion_mean - target, axis=0)
    deterministic_error = np.linalg.norm(deterministic_prediction - target, axis=0)
    baseline_error = np.linalg.norm(baseline - target, axis=0)
    error_max = max(
        float(np.nanmax(values))
        for values in (diffusion_error, deterministic_error, baseline_error)
    )
    error_max = error_max if math.isfinite(error_max) and error_max > 0 else 1.0
    change = diffusion_error - deterministic_error
    change_limit = float(np.nanmax(np.abs(change)))
    change_limit = change_limit if math.isfinite(change_limit) and change_limit > 0 else 1.0
    rasters = (
        (diffusion_error, "Diffusion vector error", "magma", 0, error_max),
        (baseline_error, "Raw baseline vector error", "magma", 0, error_max),
        (
            change,
            "Diffusion error - deterministic error",
            "RdBu_r",
            -change_limit,
            change_limit,
        ),
    )
    for axis, (field, title, cmap, minimum, maximum) in zip(axes[1], rasters, strict=True):
        mesh = axis.pcolormesh(
            longitude,
            latitude,
            field,
            shading="auto",
            cmap=cmap,
            vmin=minimum,
            vmax=maximum,
        )
        axis.set_title(title)
        axis.set_xlabel("Longitude")
        axis.set_ylabel("Latitude")
        figure.colorbar(mesh, ax=axis, label="m/s", shrink=0.8)
    figure.suptitle(f"{case['label']}: {case['timestamp']} | seed={case['seed']}")
    outputs: list[Path] = []
    for extension in ("png", "pdf"):
        path = output_dir / f"case_{case['label']}.{extension}"
        figure.savefig(path, dpi=180)
        outputs.append(path)
    plt.close(figure)
    return outputs


def visualize_diffusion(
    config: ProjectConfig,
    *,
    checkpoint: str | Path,
    metrics_json: str | Path,
    base_metrics_json: str | Path,
    case_report: str | Path,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Plot JSON aggregates and sample only the fixed cases in a deterministic report."""

    checkpoint_path = Path(checkpoint).expanduser().resolve()
    diffusion_metrics_path = Path(metrics_json).expanduser().resolve()
    deterministic_metrics_path = Path(base_metrics_json).expanduser().resolve()
    report_dir, report_metadata, cases = load_fixed_cases(case_report)
    diffusion_metrics = _read_json_mapping(diffusion_metrics_path, "diffusion metrics JSON")
    deterministic_metrics = _read_json_mapping(
        deterministic_metrics_path, "deterministic metrics JSON"
    )
    checkpoint_payload = load_checkpoint_payload(checkpoint_path)
    settings, deterministic_checkpoint_path = _validate_diffusion_visualization_inputs(
        checkpoint_path=checkpoint_path,
        deterministic_checkpoint_path=_require_checkpoint_path(
            deterministic_metrics.get("checkpoint"), field="deterministic metrics checkpoint"
        ),
        case_report_metadata=report_metadata,
        diffusion_metrics=diffusion_metrics,
        deterministic_metrics=deterministic_metrics,
        checkpoint_payload=checkpoint_payload,
    )

    device = resolve_device("cuda")
    catalog = NetCDFCatalog(config)
    inference = WindInference(
        "diffusion",
        str(checkpoint_path),
        device,
        settings,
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

    test_times = catalog.times_for_split("test")
    _validate_case_test_indices(cases, test_times)
    selected_times = [np.datetime64(case["timestamp"], "s") for case in cases]
    dataset = UVDownscalerDataset(catalog, "test", inference.statistics)
    dataset.times = selected_times
    if config.data.cache_high_res:
        catalog.ensure_high_res_cached(selected_times)

    destination = Path(output_dir).expanduser().resolve()
    figures_dir = destination / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    diffusion_copy = destination / "diffusion_metrics.json"
    deterministic_copy = destination / "deterministic_metrics.json"
    write_metrics(diffusion_metrics, diffusion_copy)
    write_metrics(deterministic_metrics, deterministic_copy)
    aggregate_outputs = _plot_diffusion_aggregates(
        diffusion_metrics, deterministic_metrics, figures_dir
    )

    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    case_summaries: list[dict[str, Any]] = []
    case_outputs: list[Path] = []
    try:
        with torch.no_grad():
            for case, batch in zip(cases, loader, strict=True):
                deterministic_pair = inference.deterministic_prediction(batch)
                deterministic_prediction = deterministic_pair[0][0].detach().cpu().numpy()
                batch_index = case["index"] // int(settings["inference_batch_size"])
                seed = diffusion_batch_seed(int(settings["seed"]), batch_index)
                members, diffusion_mean = inference.diffusion_ensemble(
                    batch, seed=seed, deterministic=deterministic_pair
                )
                if members.shape[0] != settings["ensemble_members"]:
                    raise ValueError(
                        f"Case {case['label']!r} diffusion member count {members.shape[0]} "
                        f"does not match checkpoint ensemble_members {settings['ensemble_members']}."
                    )
                diffusion_mean_array = diffusion_mean[0].detach().cpu().numpy()
                target = batch["raw_target"][0].numpy()
                baseline = batch["raw_baseline"][0].numpy()
                valid = (
                    np.isfinite(target).all(axis=0)
                    & np.isfinite(baseline).all(axis=0)
                    & np.isfinite(deterministic_prediction).all(axis=0)
                    & np.isfinite(diffusion_mean_array).all(axis=0)
                )
                diffusion_rmse = _case_rmse(diffusion_mean_array, target, valid=valid)
                deterministic_rmse = _case_rmse(deterministic_prediction, target, valid=valid)
                baseline_rmse = _case_rmse(baseline, target, valid=valid)
                case_with_seed = {**case, "seed": seed, "batch_index": batch_index}
                case_outputs.extend(
                    _plot_diffusion_case(
                        case_with_seed,
                        target,
                        baseline,
                        deterministic_prediction,
                        diffusion_mean_array,
                        catalog.high_lat,
                        catalog.high_lon,
                        figures_dir,
                    )
                )
                case_summaries.append(
                    {
                        "label": case["label"],
                        "index": case["index"],
                        "timestamp": case["timestamp"],
                        "batch_index": batch_index,
                        "seed": seed,
                        "diffusion_vector_rmse_mps": diffusion_rmse,
                        "deterministic_vector_rmse_mps": deterministic_rmse,
                        "baseline_vector_rmse_mps": baseline_rmse,
                        "diffusion_minus_deterministic_rmse_mps": (
                            diffusion_rmse - deterministic_rmse
                        ),
                        "diffusion_rmse_change_percent_vs_deterministic": (
                            100.0 * (diffusion_rmse - deterministic_rmse) / deterministic_rmse
                            if deterministic_rmse
                            else None
                        ),
                    }
                )
    finally:
        close_worker_files(dataset)

    case_summary_path = destination / "case_summary.json"
    case_summary_path.write_text(
        json.dumps(
            {
                "cases": case_summaries,
                "metric_definitions": {
                    "vector_rmse": "sqrt(mean((prediction_u-target_u)^2 + (prediction_v-target_v)^2))",
                    "diffusion_minus_deterministic_rmse": "diffusion RMSE minus embedded deterministic RMSE",
                },
            },
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )

    metadata_path = destination / "metadata.json"
    output_files = [
        diffusion_copy,
        deterministic_copy,
        case_summary_path,
        *aggregate_outputs,
        *case_outputs,
    ]
    metadata = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "inputs": {
            "diffusion_checkpoint": artifact_path(checkpoint_path),
            "deterministic_checkpoint": artifact_path(deterministic_checkpoint_path),
            "diffusion_metrics_json": artifact_path(diffusion_metrics_path),
            "deterministic_metrics_json": artifact_path(deterministic_metrics_path),
            "case_report": artifact_path(report_dir),
            "case_report_metadata": artifact_path(report_dir / "metadata.json"),
        },
        "copied_metrics": {
            "diffusion": artifact_path(diffusion_copy),
            "deterministic": artifact_path(deterministic_copy),
        },
        "diffusion_sampling": {
            key: settings[key] for key in (*_DIFFUSION_SETTING_KEYS, "inference_batch_size")
        },
        "case_sampling": {
            "source": "case_selection.selected non-null cases only",
            "seed_rule": "seed = checkpoint diffusion.seed + (original_index // inference_batch_size)",
            "diffusion_ensemble_calls": len(case_summaries),
            "embedded_deterministic_predictions": len(case_summaries),
        },
        "cases": case_summaries,
        "validation": {
            "diffusion_stage_and_split": True,
            "deterministic_stage_and_split": True,
            "metric_samples_match": True,
            "baseline_metrics_match": True,
            "diffusion_checkpoint_matches_metrics": True,
            "deterministic_checkpoint_matches_case_report": True,
            "embedded_deterministic_checkpoint_matches_case_report": True,
            "ensemble_members_match_checkpoint": True,
            "case_indices_and_timestamps_match_test_split": True,
        },
        "case_summary": artifact_path(case_summary_path),
        "output_files": [artifact_path(path) for path in output_files],
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return {
        "metadata": metadata_path,
        "case_summary": case_summary_path,
        "diffusion_metrics": diffusion_copy,
        "deterministic_metrics": deterministic_copy,
        "figures": figures_dir,
    }


def _validate_comparison_inputs(
    *,
    case_report_metadata: dict[str, Any],
    checkpoint_payload: dict[str, Any],
) -> tuple[dict[str, float | int], Path]:
    """Validate the diffusion bundle and deterministic checkpoint for case comparison."""

    settings = _checkpoint_sampling_settings(checkpoint_payload)
    report_checkpoint = _require_checkpoint_path(
        case_report_metadata.get("checkpoint"), field="case report checkpoint"
    )
    embedded_config = checkpoint_payload.get("config")
    if not isinstance(embedded_config, dict) or not isinstance(
        embedded_config.get("training"), dict
    ):
        raise ValueError("Diffusion checkpoint does not embed config.training.")
    embedded_checkpoint = _require_checkpoint_path(
        embedded_config["training"].get("deterministic_checkpoint"),
        field="checkpoint config.training.deterministic_checkpoint",
    )
    if embedded_checkpoint != report_checkpoint:
        raise ValueError(
            "Diffusion checkpoint embedded deterministic checkpoint does not match case report: "
            f"{embedded_checkpoint} != {report_checkpoint}."
        )
    return settings, report_checkpoint


def _plot_comparison_case(
    case: dict[str, Any],
    target: np.ndarray,
    baseline: np.ndarray,
    deterministic_prediction: np.ndarray,
    diffusion_mean: np.ndarray,
    latitude: np.ndarray,
    longitude: np.ndarray,
    output_dir: Path,
) -> list[Path]:
    """Plot one selected case with four shared-scale wind fields."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    raw_vectors = (
        (target, "Target"),
        (baseline, "Bilinear baseline"),
        (deterministic_prediction, "Deterministic downscaling"),
        (diffusion_mean, "Diffusion ensemble mean"),
    )
    finite_cells = np.logical_and.reduce(
        [np.isfinite(vector).all(axis=0) for vector, _ in raw_vectors]
    )
    if not finite_cells.any():
        raise ValueError(f"Case {case['label']!r} has no finite cells to plot.")
    vectors = tuple(
        (np.where(finite_cells[None, ...], vector, np.nan), title) for vector, title in raw_vectors
    )
    speeds = [np.linalg.norm(vector, axis=0)[finite_cells] for vector, _ in vectors]
    speed_max = max(float(values.max()) for values in speeds)
    speed_limit = speed_max if speed_max > 0 else 1.0
    coordinate_span = max(float(np.ptp(longitude)), float(np.ptp(latitude)))
    if not math.isfinite(coordinate_span) or coordinate_span <= 0:
        raise ValueError("Case comparison requires finite coordinates with nonzero span.")
    # Using xy units makes equal wind speeds render as equal arrow lengths in every panel.
    quiver_scale = speed_limit / (0.08 * coordinate_span)
    step = max(1, min(target.shape[-2:]) // 24)
    lon_grid, lat_grid = np.meshgrid(longitude, latitude)

    figure, axes = plt.subplots(2, 2, figsize=(15, 9), constrained_layout=True)
    for axis, (vector, title) in zip(axes.flat, vectors, strict=True):
        speed = np.linalg.norm(vector, axis=0)
        axis.pcolormesh(
            longitude,
            latitude,
            speed,
            shading="auto",
            cmap="viridis",
            vmin=0,
            vmax=speed_limit,
        )
        axis.quiver(
            lon_grid[::step, ::step],
            lat_grid[::step, ::step],
            np.ma.masked_invalid(vector[0, ::step, ::step]),
            np.ma.masked_invalid(vector[1, ::step, ::step]),
            color="#202020",
            angles="xy",
            scale_units="xy",
            scale=quiver_scale,
        )
        axis.set_title(title)
        axis.set_xlabel("Longitude")
        axis.set_ylabel("Latitude")
    figure.colorbar(
        ScalarMappable(norm=Normalize(vmin=0, vmax=speed_limit), cmap="viridis"),
        ax=axes.ravel().tolist(),
        label="Wind speed (m/s)",
        shrink=0.8,
    )
    figure.suptitle(f"{case['label']}: {case['timestamp']} | seed={case['seed']}")
    outputs: list[Path] = []
    for extension in ("png", "pdf"):
        path = output_dir / f"{case['label']}.{extension}"
        figure.savefig(path, dpi=180)
        outputs.append(path)
    plt.close(figure)
    return outputs


def visualize_comparison(
    config: ProjectConfig,
    *,
    checkpoint: str | Path,
    case_report: str | Path,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Plot fixed deterministic-selected cases with all four wind fields."""

    checkpoint_path = Path(checkpoint).expanduser().resolve()
    report_dir, report_metadata, cases = load_fixed_cases(case_report)
    checkpoint_payload = load_checkpoint_payload(checkpoint_path)
    settings, deterministic_checkpoint_path = _validate_comparison_inputs(
        case_report_metadata=report_metadata,
        checkpoint_payload=checkpoint_payload,
    )

    device = resolve_device("cuda")
    catalog = NetCDFCatalog(config)
    inference = WindInference(
        "diffusion",
        str(checkpoint_path),
        device,
        settings,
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

    test_times = catalog.times_for_split("test")
    _validate_case_test_indices(cases, test_times)
    selected_times = [np.datetime64(case["timestamp"], "s") for case in cases]
    dataset = UVDownscalerDataset(catalog, "test", inference.statistics)
    dataset.times = selected_times
    if config.data.cache_high_res:
        catalog.ensure_high_res_cached(selected_times)

    destination = Path(output_dir).expanduser().resolve()
    figures_dir = destination / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    case_records: list[dict[str, Any]] = []
    output_files: list[Path] = []
    try:
        with torch.no_grad():
            for case, batch in zip(cases, loader, strict=True):
                deterministic_pair = inference.deterministic_prediction(batch)
                deterministic_prediction = deterministic_pair[0][0].detach().cpu().numpy()
                batch_index = case["index"] // int(settings["inference_batch_size"])
                seed = diffusion_batch_seed(int(settings["seed"]), batch_index)
                members, diffusion_mean = inference.diffusion_ensemble(
                    batch, seed=seed, deterministic=deterministic_pair
                )
                if members.shape[0] != settings["ensemble_members"]:
                    raise ValueError(
                        f"Case {case['label']!r} diffusion member count {members.shape[0]} "
                        f"does not match checkpoint ensemble_members {settings['ensemble_members']}."
                    )
                diffusion_mean_array = diffusion_mean[0].detach().cpu().numpy()
                target = batch["raw_target"][0].numpy()
                baseline = batch["raw_baseline"][0].numpy()
                case_with_seed = {**case, "seed": seed, "batch_index": batch_index}
                case_outputs = _plot_comparison_case(
                    case_with_seed,
                    target,
                    baseline,
                    deterministic_prediction,
                    diffusion_mean_array,
                    catalog.high_lat,
                    catalog.high_lon,
                    figures_dir,
                )
                output_files.extend(case_outputs)
                case_records.append(
                    {
                        "label": case["label"],
                        "index": case["index"],
                        "timestamp": case["timestamp"],
                        "batch_index": batch_index,
                        "seed": seed,
                        "figures": [artifact_path(path) for path in case_outputs],
                    }
                )
    finally:
        close_worker_files(dataset)

    metadata_path = destination / "metadata.json"
    metadata = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "inputs": {
            "diffusion_checkpoint": artifact_path(checkpoint_path),
            "deterministic_checkpoint": artifact_path(deterministic_checkpoint_path),
            "case_report": artifact_path(report_dir),
            "case_report_metadata": artifact_path(report_dir / "metadata.json"),
        },
        "panel_order": [
            "target",
            "bilinear_baseline",
            "deterministic",
            "diffusion_ensemble_mean",
        ],
        "diffusion_sampling": {
            key: settings[key] for key in (*_DIFFUSION_SETTING_KEYS, "inference_batch_size")
        },
        "case_sampling": {
            "source": "case_selection.selected non-null cases only",
            "seed_rule": "seed = checkpoint diffusion.seed + (original_index // inference_batch_size)",
            "diffusion_ensemble_calls": len(case_records),
            "embedded_deterministic_predictions": len(case_records),
        },
        "cases": case_records,
        "validation": {
            "case_report_split_is_test": True,
            "embedded_deterministic_checkpoint_matches_case_report": True,
            "ensemble_members_match_checkpoint": True,
            "case_indices_and_timestamps_match_test_split": True,
            "grid_and_coordinates_match_checkpoint": True,
        },
        "output_files": [artifact_path(path) for path in output_files],
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return {"metadata": metadata_path, "figures": figures_dir}
