from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from uvdownscaler.baseline_analysis import (
    _periods,
    _Stats,
    analyze_baseline_residuals,
    write_baseline_analysis,
)
from uvdownscaler.evaluation import _RegionAccumulator


def test_baseline_analysis_preserves_periods_regions_and_counts(project_config, tmp_path):
    result = analyze_baseline_residuals(project_config, limit=1)
    assert result["metadata"]["samples"] == 1
    assert set(result["periods"]) == {"2024-01", "2024", "all"}
    all_cells = sum(
        result["periods"]["all"][speed]["all"]["delta_u"]["count"]
        for speed in result["periods"]["all"]
    )
    assert all_cells == 9 * 15
    for speed in result["periods"]["all"]:
        region = result["periods"]["all"][speed]
        assert region["all"]["delta_u"]["count"] == (
            region["land"]["delta_u"]["count"] + region["sea"]["delta_u"]["count"]
        )
    output = write_baseline_analysis(result, tmp_path)
    assert {path.name for path in output.values()} == {
        "baseline_residuals.json",
        "baseline_residuals.csv",
        "baseline_residuals_histograms.json",
        "baseline_residuals.svg",
    }
    rendered = json.loads(output["json"].read_text())
    assert rendered["metadata"]["samples"] == 1
    assert rendered["metadata"]["config"]["data"]["root"] == "data/uv10"
    assert all(
        not Path(path).is_absolute()
        for paths in rendered["metadata"]["source_files"].values()
        for path in paths
    )
    assert "histograms" not in rendered
    assert "P5-P95" in output["svg"].read_text()
    assert "p99" in output["csv"].read_text().splitlines()[0]
    histogram_count = sum(
        row["count"]
        for key, rows in result["histograms"].items()
        if key.startswith("all/") and key.endswith("/all/delta_u")
        for row in rows
    )
    assert histogram_count == all_cells


def test_baseline_analysis_rejects_negative_limit(project_config):
    with pytest.raises(ValueError, match="positive"):
        analyze_baseline_residuals(project_config, limit=-1)

    with pytest.raises(ValueError, match="positive"):
        analyze_baseline_residuals(project_config, limit=0)


def test_speed_boundaries_regions_empty_bins_and_histogram_quantiles():
    target_speeds = np.array([3.0, 5.0, 8.0, 12.0])
    speed_indices = np.digitize(target_speeds, [3.0, 5.0, 8.0, 12.0], right=False)
    assert speed_indices.tolist() == [1, 2, 3, 4]
    assert _periods(np.datetime64("2024-02-01T00:00")) == ("2024-02", "2024", "all")

    stats = _Stats()
    values = np.array([-0.01, 0.0, 1.0, 2.0, 3.0])
    stats.add(values)
    result = stats.result(len(values))
    assert result["count"] == 5
    assert result["min"] == pytest.approx(-0.01)
    assert result["max"] == pytest.approx(3.0)
    assert result["p50"] == pytest.approx(1.05)
    for probability, key in ((0.05, "p5"), (0.50, "p50"), (0.95, "p95")):
        exact = np.sort(values)[int(np.floor(probability * (len(values) - 1)))]
        assert abs(result[key] - exact) <= 0.051
    assert sum(row["count"] for row in stats.histogram_result()) == result["count"]

    with pytest.raises(ValueError, match="Non-finite"):
        _Stats().add(np.array([np.nan]))


def test_known_speed_rmse_matches_evaluation_accumulator_and_negative_residuals():
    target = torch.tensor([3.0, 5.0, 8.0, 12.0]).view(1, 1, 1, 4)
    target = torch.cat((target, torch.zeros_like(target)), dim=1)
    baseline = torch.zeros_like(target)
    validity = torch.ones(1, 1, 1, 4)
    accumulator = _RegionAccumulator()
    accumulator.add_deterministic(baseline, target, validity, wind_direction_min_speed=0.5)
    expected = float(np.sqrt(np.mean(np.square([3.0, 5.0, 8.0, 12.0]))))
    metrics = accumulator.result(ensemble=False)
    assert metrics["vector_rmse"] == pytest.approx(expected)
    assert metrics["wind_speed_rmse"] == pytest.approx(expected)
    assert metrics["u_bias"] == pytest.approx(-7.0)


def test_analysis_uses_known_cross_month_samples_and_matches_evaluator(
    monkeypatch, project_config, tmp_path
):
    times = [np.datetime64("2024-01-01T00"), np.datetime64("2024-02-01T00")]
    target_values = np.array(
        [[3.0, 5.0, 8.0, 12.0, 2.0], [3.0, 5.0, 8.0, 12.0, 2.0]], dtype=np.float32
    )
    target_v = np.array([[0.0, 0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
    baseline_values = np.array(
        [[0.0, 0.0, 0.0, 0.0, 0.0], [4.0, 4.0, 4.0, 4.0, 1.0]], dtype=np.float32
    )
    masks = np.array([1.0, 0.0, 1.0, 0.0, 1.0], dtype=np.float32).reshape(1, 5)

    class FakeCatalog:
        def __init__(self, config):
            self.config = config
            self.static_file = tmp_path / "static.nc"
            self.low_time_locations = {
                time - np.timedelta64(offset, "h"): (tmp_path / "low.nc", 0)
                for time in times
                for offset in (2, 1, 0)
            }
            self.high_time_locations = {time: (tmp_path / "high.nc", 0) for time in times}

        def times_for_split(self, split):
            return list(times)

    class FakeDataset:
        _files = None

        def __init__(self, catalog, split, statistics):
            self.times = list(times)

        def __getitem__(self, index):
            return {
                "raw_target": torch.from_numpy(np.stack((target_values[index], target_v[index]))),
                "raw_baseline": torch.from_numpy(
                    np.stack((baseline_values[index], np.zeros(5, dtype=np.float32)))
                ),
                "mask": torch.from_numpy(masks.copy()),
            }

    monkeypatch.setattr("uvdownscaler.baseline_analysis.NetCDFCatalog", FakeCatalog)
    monkeypatch.setattr("uvdownscaler.baseline_analysis.UVDownscalerDataset", FakeDataset)
    result = analyze_baseline_residuals(project_config)

    assert result["metadata"]["samples"] == 2
    assert result["metadata"]["period_info"]["2024-01"]["samples"] == 1
    assert result["metadata"]["period_info"]["2024-02"]["samples"] == 1
    all_period = result["periods"]["all"]
    assert [all_period[key]["all"]["delta_u"]["count"] for key in all_period] == [2, 2, 2, 2, 2]
    assert all_period["speed_3_5"]["all"]["delta_speed"]["min"] == pytest.approx(-1.0)
    assert all_period["speed_3_5"]["all"]["delta_u"]["mean"] == pytest.approx(1.0)
    assert all_period["speed_ge_12"]["land"]["delta_u"]["count"] == 0
    assert all_period["speed_ge_12"]["sea"]["delta_u"]["count"] == 2
    assert all_period["speed_3_5"]["all"]["delta_u"]["rmse"] == pytest.approx(np.sqrt(5.0))

    target = torch.from_numpy(np.stack((target_values, target_v), axis=1)[:, :, None, :])
    baseline = torch.from_numpy(
        np.stack((baseline_values, np.zeros_like(baseline_values)), axis=1)[:, :, None, :]
    )
    evaluator = _RegionAccumulator()
    evaluator.add_deterministic(
        baseline[:, :, :, :1], target[:, :, :, :1], torch.ones(2, 1, 1, 1), 0.5
    )
    assert all_period["speed_3_5"]["all"]["delta_u"]["rmse"] == pytest.approx(
        evaluator.result(ensemble=False)["vector_rmse"]
    )
    low_evaluator = _RegionAccumulator()
    low_evaluator.add_deterministic(
        baseline[:, :, :, 4:], target[:, :, :, 4:], torch.ones(2, 1, 1, 1), 0.5
    )
    low_metrics = low_evaluator.result(ensemble=False)
    assert all_period["speed_0_3"]["all"]["vector_magnitude"]["rmse"] == pytest.approx(
        low_metrics["vector_rmse"]
    )
    assert all_period["speed_0_3"]["all"]["delta_speed"]["rmse"] == pytest.approx(
        low_metrics["wind_speed_rmse"]
    )
