"""Checkpoint-free baseline residual analysis."""

from __future__ import annotations

import copy
import csv
import dataclasses
import json
import logging
import math
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from html import escape
from pathlib import Path
from typing import Any

import numpy as np

from uvdownscaler.config import ProjectConfig
from uvdownscaler.data import NetCDFCatalog, UVDownscalerDataset, close_worker_files
from uvdownscaler.portable_paths import PORTABLE_DATA_ROOT, artifact_path, data_path

_SPEED_BINS = (
    ("speed_0_3", 0.0, 3.0),
    ("speed_3_5", 3.0, 5.0),
    ("speed_5_8", 5.0, 8.0),
    ("speed_8_12", 8.0, 12.0),
    ("speed_ge_12", 12.0, None),
)
_VARIABLES = ("delta_speed", "delta_u", "delta_v", "vector_magnitude")
_REGIONS = ("all", "land", "sea")
_HISTOGRAM_WIDTH = 0.1
_LOGGER = logging.getLogger(__name__)


@dataclass
class _Stats:
    count: int = 0
    total: float = 0.0
    square_total: float = 0.0
    absolute_total: float = 0.0
    minimum: float = math.inf
    maximum: float = -math.inf
    histogram: dict[int, int] = field(default_factory=dict)

    def add(self, values: np.ndarray) -> None:
        values = np.asarray(values, dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise ValueError("Non-finite residual encountered during baseline analysis")
        if values.size == 0:
            return
        self.count += int(values.size)
        self.total += float(values.sum())
        self.square_total += float(np.square(values).sum())
        self.absolute_total += float(np.abs(values).sum())
        self.minimum = min(self.minimum, float(values.min()))
        self.maximum = max(self.maximum, float(values.max()))
        indices, counts = np.unique(
            np.floor(values / _HISTOGRAM_WIDTH).astype(np.int64), return_counts=True
        )
        for index, count in zip(indices.tolist(), counts.tolist(), strict=True):
            self.histogram[index] = self.histogram.get(index, 0) + int(count)

    def result(self, denominator: int) -> dict[str, Any]:
        if not self.count:
            return {
                "count": 0,
                "proportion": 0.0,
                "mean": None,
                "population_std": None,
                "min": None,
                "max": None,
                "mae": None,
                "rmse": None,
                "p5": None,
                "p25": None,
                "p50": None,
                "p75": None,
                "p95": None,
                "p99": None,
            }
        mean = self.total / self.count
        variance = max(self.square_total / self.count - mean * mean, 0.0)
        return {
            "count": self.count,
            "proportion": self.count / denominator if denominator else 0.0,
            "mean": mean,
            "population_std": math.sqrt(variance),
            "min": self.minimum,
            "max": self.maximum,
            "mae": self.absolute_total / self.count,
            "rmse": math.sqrt(self.square_total / self.count),
            "p5": self.quantile(0.05),
            "p25": self.quantile(0.25),
            "p50": self.quantile(0.50),
            "p75": self.quantile(0.75),
            "p95": self.quantile(0.95),
            "p99": self.quantile(0.99),
        }

    def quantile(self, probability: float) -> float:
        rank = probability * (self.count - 1)
        cumulative = 0
        for index in sorted(self.histogram):
            cumulative += self.histogram[index]
            if cumulative > rank:
                return (index + 0.5) * _HISTOGRAM_WIDTH
        return self.maximum

    def histogram_result(self) -> list[dict[str, float | int]]:
        return [
            {"bin_lower": index * _HISTOGRAM_WIDTH, "bin_width": _HISTOGRAM_WIDTH, "count": count}
            for index, count in sorted(self.histogram.items())
        ]


def _new_stats() -> _Stats:
    return _Stats()


def _periods(timestamp: np.datetime64) -> tuple[str, ...]:
    label = np.datetime_as_string(timestamp, unit="M")
    return (label, label[:4], "all")


def analyze_baseline_residuals(
    config: ProjectConfig, *, split: str = "test", limit: int | None = None
) -> dict[str, Any]:
    """Analyze physical target minus same-time bilinear-interpolated baseline."""
    catalog = NetCDFCatalog(config)
    times = catalog.times_for_split(split)
    if limit is not None:
        if limit <= 0:
            raise ValueError("limit must be positive when provided")
        times = times[:limit]
    dataset = UVDownscalerDataset(catalog, split, None)
    dataset.times = times
    values: dict[str, dict[str, dict[str, dict[str, _Stats]]]] = defaultdict(
        lambda: defaultdict(
            lambda: defaultdict(lambda: {name: _new_stats() for name in _VARIABLES})
        )
    )
    sample_count = 0
    try:
        for timestamp in times:
            sample = dataset[sample_count]
            target = sample["raw_target"].numpy()
            baseline = sample["raw_baseline"].numpy()
            mask = sample["mask"].numpy()[0]
            target_speed = np.hypot(target[0], target[1])
            baseline_speed = np.hypot(baseline[0], baseline[1])
            residuals = {
                "delta_speed": target_speed - baseline_speed,
                "delta_u": target[0] - baseline[0],
                "delta_v": target[1] - baseline[1],
            }
            residuals["vector_magnitude"] = np.hypot(residuals["delta_u"], residuals["delta_v"])
            speed_index = np.digitize(target_speed, [3.0, 5.0, 8.0, 12.0], right=False)
            for period in _periods(timestamp):
                for bin_index, (bin_name, _, _) in enumerate(_SPEED_BINS):
                    speed_valid = speed_index == bin_index
                    for region in _REGIONS:
                        region_valid = (
                            np.ones(mask.shape, dtype=bool)
                            if region == "all"
                            else (mask > 0.5 if region == "land" else mask <= 0.5)
                        )
                        valid = speed_valid & region_valid
                        for name, residual in residuals.items():
                            values[period][bin_name][region][name].add(residual[valid])
            sample_count += 1
            if sample_count == 1 or sample_count % 100 == 0 or sample_count == len(times):
                print(
                    f"baseline residual analysis: {sample_count}/{len(times)} samples",
                    file=sys.stderr,
                    flush=True,
                )
    finally:
        close_worker_files(dataset)
    used_low = {
        str(catalog.low_time_locations[t][0])
        for timestamp in times
        for t in (
            timestamp - np.timedelta64(offset, "h")
            for offset in range(config.data.history_hours, -1, -1)
        )
    }
    used_high = {str(catalog.high_time_locations[timestamp][0]) for timestamp in times}
    period_times: dict[str, list[str]] = defaultdict(list)
    for timestamp in times:
        rendered = np.datetime_as_string(timestamp, unit="s")
        for period in _periods(timestamp):
            period_times[period].append(rendered)
    payload: dict[str, Any] = {
        "metadata": {
            "split": split,
            "samples": sample_count,
            "source": "NetCDFCatalog + UVDownscalerDataset raw_target/raw_baseline",
            "source_files": {
                "low_res": sorted(used_low),
                "high_res": sorted(used_high),
                "static": [str(catalog.static_file)],
            },
            "config": dataclasses.asdict(config),
            "period_info": {
                period: {
                    "samples": len(period_values),
                    "start": min(period_values),
                    "end": max(period_values),
                }
                for period, period_values in period_times.items()
            },
            "units": {
                "delta_speed": "m/s",
                "delta_u": "m/s",
                "delta_v": "m/s",
                "vector_magnitude": "m/s",
            },
            "histogram_bin_width_mps": _HISTOGRAM_WIDTH,
            "quantile_method": "discrete histogram order statistic rank=floor(p*(n-1)); bin midpoint error <= 0.05 m/s",
            "speed_bins": [
                {"key": key, "lower_mps": low, "upper_mps": high} for key, low, high in _SPEED_BINS
            ],
        },
        "periods": {},
    }
    for period, bins in values.items():
        denominators = {
            region: sum(stats["delta_speed"].count for b in bins.values() for stats in [b[region]])
            for region in _REGIONS
        }
        payload["periods"][period] = {}
        for bin_name, regions in bins.items():
            payload["periods"][period][bin_name] = {}
            for region, stats_by_variable in regions.items():
                payload["periods"][period][bin_name][region] = {
                    name: stats.result(denominators[region])
                    for name, stats in stats_by_variable.items()
                }
    payload["histograms"] = _histograms(values)
    return payload


def _histograms(values: dict[str, Any]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for period, bins in values.items():
        for bin_name, regions in bins.items():
            for region, stats in regions.items():
                for variable, accumulator in stats.items():
                    output[f"{period}/{bin_name}/{region}/{variable}"] = (
                        accumulator.histogram_result()
                    )
    return output


def write_baseline_analysis(payload: dict[str, Any], output_dir: str | Path) -> dict[str, Path]:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    json_path = destination / "baseline_residuals.json"
    histogram_path = destination / "baseline_residuals_histograms.json"
    csv_path = destination / "baseline_residuals.csv"
    svg_path = destination / "baseline_residuals.svg"
    histogram = payload.get("histograms", {})
    json_payload = {key: value for key, value in payload.items() if key != "histograms"}
    metadata = copy.deepcopy(json_payload.get("metadata", {}))
    json_payload["metadata"] = metadata
    root = metadata.get("config", {}).get("data", {}).get("root")
    if root:
        source_files = metadata.get("source_files", {})
        metadata["source_files"] = {
            key: [data_path(value, root) for value in paths] for key, paths in source_files.items()
        }
        metadata["config"]["data"]["root"] = PORTABLE_DATA_ROOT.as_posix()
        for section, keys in {
            "data": ("statistics_file",),
            "training": (
                "deterministic_checkpoint",
                "diffusion_checkpoint",
                "resume",
                "log_dir",
                "checkpoint_dir",
            ),
            "diffusion": ("residual_statistics_dir",),
            "output": ("directory",),
        }.items():
            values = metadata["config"].get(section, {})
            for key in keys:
                value = values.get(key)
                if value and Path(value).is_absolute():
                    values[key] = artifact_path(value)
    json_path.write_text(
        json.dumps(json_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    histogram_path.write_text(json.dumps(histogram, indent=2) + "\n", encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        fields = (
            "count",
            "proportion",
            "mean",
            "population_std",
            "min",
            "max",
            "mae",
            "rmse",
            "p5",
            "p25",
            "p50",
            "p75",
            "p95",
            "p99",
        )
        writer.writerow(("period", "speed_bin", "region", "variable", *fields))
        for period, bins in payload["periods"].items():
            for bin_name, regions in bins.items():
                for region, variables in regions.items():
                    for variable, result in variables.items():
                        writer.writerow(
                            (
                                period,
                                bin_name,
                                region,
                                variable,
                                *(result[field] for field in fields),
                            )
                        )
    _write_svg(payload, svg_path)
    return {"json": json_path, "csv": csv_path, "histograms": histogram_path, "svg": svg_path}


def _write_svg(payload: dict[str, Any], path: Path) -> None:
    """Write a labelled P5/P50/P95 interval plot for all-region groups."""
    rows = []
    for period, bins in payload["periods"].items():
        for bin_name, regions in bins.items():
            result = regions["all"]["delta_speed"]
            if result["count"]:
                rows.append((f"{period} / {bin_name}", result["p5"], result["p50"], result["p95"]))
    if not rows:
        path.write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="760" height="100"><text x="20" y="55">No non-empty groups</text></svg>\n',
            encoding="utf-8",
        )
        return
    minimum = min(row[1] for row in rows)
    maximum = max(row[3] for row in rows)
    span = max(maximum - minimum, 1.0)
    left, right, row_height = 230, 730, 28
    width, height = 780, 45 + row_height * len(rows)

    def x(value: float) -> float:
        return left + (value - minimum) / span * (right - left)

    zero_x = x(0.0) if minimum <= 0 <= maximum else None
    labels = "".join(
        f'<text x="4" y="{35 + i * row_height}">{escape(label)}</text>'
        for i, (label, *_rest) in enumerate(rows)
    )
    intervals = "".join(
        f'<line x1="{x(p5):.1f}" y1="{30 + i * row_height}" x2="{x(p95):.1f}" y2="{30 + i * row_height}" stroke="#2563eb" stroke-width="6"/>'
        f'<circle cx="{x(p50):.1f}" cy="{30 + i * row_height}" r="4" fill="#dc2626"/>'
        for i, (_, p5, p50, p95) in enumerate(rows)
    )
    zero = (
        f'<line x1="{zero_x:.1f}" y1="22" x2="{zero_x:.1f}" y2="{height - 12}" stroke="#111" stroke-dasharray="4 3"/>'
        if zero_x is not None
        else ""
    )
    ticks = "".join(
        f'<text x="{x(value) - 12:.1f}" y="{height - 2}">{value:.1f}</text>'
        for value in np.linspace(minimum, maximum, 5)
    )
    legend = '<text x="4" y="15">delta_speed (m/s): blue P5-P95, red P50, dashed zero</text>'
    path.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">{legend}{labels}{zero}{intervals}{ticks}</svg>\n',
        encoding="utf-8",
    )
