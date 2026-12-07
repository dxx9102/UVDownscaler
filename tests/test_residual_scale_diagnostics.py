from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

import uvdownscaler.residual_scale_diagnostics as diagnostics
from uvdownscaler.data import TerrainStatistics, TrainingStatistics, WindStatistics
from uvdownscaler.residual_scale_diagnostics import (
    _cpu_boolean_batch_fields,
    _normalize_target_wind,
    _RegionAccumulator,
    _resolve_coordinate_spaces,
    _scale_result,
    decompose_pointwise_scale,
    decompose_vector_projection,
    fit_scalar_scale,
    select_times,
)


def test_pointwise_scale_decomposition_is_orthogonal() -> None:
    result = decompose_pointwise_scale(
        np.asarray([[2.0, 0.0]]), np.asarray([[3.0, 1.0]]), epsilon=1.0e-8
    )

    assert result.count == 1
    assert result.zero_direction_count == 0
    assert result.scales == pytest.approx([1.5])
    assert result.baseline_sse == pytest.approx(2.0)
    assert result.parallel_sse == pytest.approx(1.0)
    assert result.perpendicular_sse == pytest.approx(1.0)
    correction = np.asarray([[1.0, 1.0]])
    perpendicular = correction - (result.scales[0] - 1.0) * np.asarray([[2.0, 0.0]])
    assert float(perpendicular[0] @ np.asarray([2.0, 0.0])) == pytest.approx(0.0)

    projection = decompose_vector_projection(correction, np.asarray([[2.0, 0.0]]), epsilon=1.0e-8)
    coefficient = float(correction[0] @ np.asarray([2.0, 0.0])) / 4.0
    parallel = coefficient * np.asarray([[2.0, 0.0]])
    perpendicular = correction - parallel
    assert projection.parallel_sse + projection.perpendicular_sse == pytest.approx(
        projection.total_sse
    )
    assert np.allclose(parallel + perpendicular, correction)
    assert float(perpendicular[0] @ np.asarray([2.0, 0.0])) == pytest.approx(0.0)


def test_scalar_scale_matches_least_squares_solution() -> None:
    result = fit_scalar_scale(
        np.asarray([[1.0, 0.0], [2.0, 0.0]]),
        np.asarray([[2.0, 0.0], [2.0, 0.0]]),
        epsilon=1.0e-8,
    )

    assert result.scale == pytest.approx(1.2)
    assert result.denominator == pytest.approx(5.0)
    assert result.residual_sse == pytest.approx(0.8)
    assert result.zero_direction_count == 0


def test_zero_baseline_direction_uses_identity_scale_without_division() -> None:
    baseline = np.asarray([[0.0, 0.0], [1.0, 0.0]])
    target = np.asarray([[1.0, 2.0], [2.0, 0.0]])

    pointwise = decompose_pointwise_scale(baseline, target, epsilon=1.0e-8)
    scalar = fit_scalar_scale(baseline, target, epsilon=1.0e-8)
    projection = decompose_vector_projection(
        np.asarray([[1.0, 2.0], [1.0, 2.0]]), baseline, epsilon=1.0e-8
    )

    assert pointwise.zero_direction_count == 1
    assert pointwise.scales == pytest.approx([2.0])
    assert scalar.scale == pytest.approx(2.0)
    assert scalar.zero_direction_count == 1
    assert projection.zero_direction_count == 1
    assert math.isfinite(pointwise.baseline_sse)
    assert math.isfinite(scalar.residual_sse)


def test_select_times_uses_inclusive_month_and_calendar_date_bounds() -> None:
    times = [
        np.datetime64("2024-06-30T23:00"),
        np.datetime64("2024-07-01T00:00"),
        np.datetime64("2024-09-30T23:00"),
        np.datetime64("2024-10-01T00:00"),
    ]

    selected = select_times(times, months=(7, 9), start="2024-07-01", end="2024-09-30")

    assert selected == [times[1], times[2]]


def test_select_times_preserves_nanosecond_data_key() -> None:
    timestamp = np.datetime64("2024-07-01T00:00:00.000000000")
    locations = {timestamp: "target"}

    selected = select_times([timestamp], months=(7,), start="2024-07-01", end="2024-07-31")

    assert selected[0] == timestamp
    assert selected[0].dtype == timestamp.dtype
    assert locations[selected[0]] == "target"


def test_target_normalization_uses_target_wind_mean_and_standard_deviation() -> None:
    statistics = TrainingStatistics(
        input_wind=WindStatistics(0.0, 1.0, 0.0, 1.0),
        target_wind=WindStatistics(1.0, 2.0, -2.0, 4.0),
        terrain=TerrainStatistics(0.0, 1.0),
    )
    physical = torch.tensor([[[[3.0, 5.0]], [[2.0, 6.0]]]])

    normalized = _normalize_target_wind(physical, statistics)

    torch.testing.assert_close(
        normalized,
        torch.tensor([[[[1.0, 2.0]], [[1.0, 2.0]]]]),
    )
    assert _resolve_coordinate_spaces("both") == ("target_normalized", "physical")


def test_sample_scale_is_fitted_separately_for_each_sample() -> None:
    accumulator = _RegionAccumulator(month="2024-07", region="all")
    baseline = np.asarray([[1.0, 0.0], [0.0, 1.0]])
    first_target = np.asarray([[2.0, 0.0], [0.0, 2.0]])
    second_target = np.asarray([[5.0, 0.0], [0.0, 5.0]])
    validity = np.asarray([True, True])

    accumulator.add(baseline, first_target, first_target, validity, epsilon=1.0e-8)
    accumulator.add(baseline, second_target, second_target, validity, epsilon=1.0e-8)
    result = accumulator.result()

    assert result["samples_with_extreme_cells"] == 2
    assert result["sample_region_scale"]["scales"]["minimum"] == pytest.approx(2.0)
    assert result["sample_region_scale"]["scales"]["maximum"] == pytest.approx(5.0)
    assert result["sample_region_scale"]["corrected_sse"] == pytest.approx(0.0)
    assert result["month_region_global_scale"]["corrected_sse"] > 0.0
    assert result["current_prediction"]["vector_rmse"] == pytest.approx(0.0)
    assert result["current_prediction"]["wind_speed_rmse"] == pytest.approx(0.0)
    assert result["current_prediction"]["normalized_vector_norm_rmse"] is None


def test_cpu_boolean_batch_fields_preserve_shape_and_boolean_semantics() -> None:
    mask = torch.tensor(
        [
            [[[0.0, 1.0], [0.4, 0.6]]],
            [[[1.0, 0.0], [0.6, 0.4]]],
        ]
    )
    extreme = torch.tensor([[[False, True], [True, False]], [[True, False], [False, True]]])

    land, selected_extreme = _cpu_boolean_batch_fields(mask, extreme)

    assert land.shape == (2, 4)
    assert selected_extreme.shape == (2, 4)
    assert land.dtype == np.bool_
    assert selected_extreme.dtype == np.bool_
    np.testing.assert_array_equal(land, [[False, True, False, True], [True, False, True, False]])
    np.testing.assert_array_equal(
        selected_extreme, [[False, True, True, False], [True, False, False, True]]
    )
    with pytest.raises(ValueError, match="mask must have shape"):
        _cpu_boolean_batch_fields(torch.zeros(2, 2, 2), torch.zeros(2, 2, dtype=torch.bool))
    with pytest.raises(ValueError, match="extreme must have shape"):
        _cpu_boolean_batch_fields(torch.zeros(2, 1, 2, 2), torch.zeros(2, 3, dtype=torch.bool))


def test_accumulator_normalizes_numeric_validity_and_rejects_wrong_shape() -> None:
    accumulator = _RegionAccumulator(month="2024-07", region="all")
    baseline = np.asarray([[1.0, 0.0], [0.0, 1.0]])
    target = np.asarray([[2.0, 0.0], [0.0, 2.0]])

    accumulator.add(baseline, target, target, np.asarray([0, 1]), epsilon=1.0e-8)

    assert accumulator.count == 1
    assert accumulator.samples_with_extreme_cells == 1
    with pytest.raises(ValueError, match="one entry per vector"):
        accumulator.add(
            baseline,
            target,
            target,
            np.asarray([True], dtype=bool),
            epsilon=1.0e-8,
        )


def test_scale_result_sse_shares_sum_to_one() -> None:
    result = _scale_result(
        count=2,
        zero_direction_count=0,
        baseline_sse=10.0,
        residual_sse=3.0,
        scales={"count": 1, "scale": 1.2},
    )

    assert result["scale_explained_sse_share"] + result[
        "residual_required_sse_share"
    ] == pytest.approx(1.0)


def test_analysis_streams_july_and_september_batches(
    project_config, tmp_path: Path, monkeypatch
) -> None:
    times = [
        np.datetime64("2024-07-10T00:00"),
        np.datetime64("2024-07-11T00:00"),
        np.datetime64("2024-09-10T00:00"),
    ]
    high_lat = torch.tensor([1.0])
    high_lon = torch.tensor([0.0, 1.0])
    latitude_values = high_lat.numpy()
    longitude_values = high_lon.numpy()

    class FakeCatalog:
        root = tmp_path / "data"
        shape = (1, 2)
        high_lat = latitude_values
        high_lon = longitude_values

        def __init__(self, config):
            self.config = config

        def ensure_high_res_cached(self, selected_times):
            del selected_times

        def log_high_res_cache_summary(self):
            return None

    class FakeDataset:
        _files = None

        def __init__(self, catalog, split, statistics):
            del catalog, split, statistics
            self.times = list(times)

        def __len__(self):
            return len(self.times)

        def __getitem__(self, index):
            baseline = torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]]])
            scale = (2.0, 5.0, 8.0)[index]
            return {
                "raw_baseline": baseline,
                "raw_target": baseline * scale,
                "mask": torch.tensor([[[0.0, 1.0]]]),
            }

    class FakeInference:
        def __init__(self, stage, checkpoint, device, diffusion_config, config):
            del stage, checkpoint, device, diffusion_config, config
            self.statistics = TrainingStatistics(
                input_wind=WindStatistics(0.0, 1.0, 0.0, 1.0),
                target_wind=WindStatistics(0.0, 1.0, 0.0, 2.0),
                terrain=TerrainStatistics(0.0, 1.0),
            )
            self.payload = {
                "grid": {
                    "shape": list(FakeCatalog.shape),
                    "latitude": high_lat,
                    "longitude": high_lon,
                }
            }

        def deterministic_batch(self, batch):
            return batch["raw_target"]

    monkeypatch.setattr(diagnostics, "WindInference", FakeInference)
    monkeypatch.setattr(diagnostics, "NetCDFCatalog", FakeCatalog)
    monkeypatch.setattr(diagnostics, "UVDownscalerDataset", FakeDataset)
    monkeypatch.setattr(diagnostics, "resolve_device", lambda request: torch.device("cpu"))
    monkeypatch.setattr(project_config.data, "cache_high_res", True)

    paths = diagnostics.analyze_residual_scale_decomposition(
        project_config,
        checkpoint=tmp_path / "unused.ckpt",
        output_dir=tmp_path / "results",
        months=(7, 9),
        threshold_mps=0.0,
        batch_size=2,
        device_request="cpu",
    )
    payload = json.loads(paths["json"].read_text(encoding="utf-8"))

    assert payload["metadata"]["month_sample_counts"] == {"2024-07": 2, "2024-09": 1}
    assert payload["metadata"]["coordinate_space"] == "target_normalized"
    monthly = payload["coordinate_space_results"]["target_normalized"]["monthly"]
    assert monthly["2024-07"]["all"]["sample_region_scale"]["scales"]["minimum"] == pytest.approx(
        2.0
    )
    assert monthly["2024-09"]["all"]["sample_region_scale"]["scales"]["minimum"] == pytest.approx(
        8.0
    )
    assert monthly["2024-09"]["all"]["samples_with_extreme_cells"] == 1
    assert monthly["2024-09"]["all"]["current_prediction"]["wind_speed_rmse"] is None
    assert monthly["2024-09"]["all"]["current_prediction"][
        "normalized_vector_norm_rmse"
    ] == pytest.approx(0.0)
    with paths["csv"].open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert {row["method"] for row in rows} == {
        "pointwise_scale",
        "sample_region_scale",
        "month_region_global_scale",
    }
    global_rows = [row for row in rows if row["method"] == "month_region_global_scale"]
    assert global_rows
    for row in global_rows:
        assert row["scale_p50"] != ""
        assert row["scale_p5"] == ""
        assert row["scale_p95"] == ""
        assert row["coordinate_space"] == "target_normalized"

    both_paths = diagnostics.analyze_residual_scale_decomposition(
        project_config,
        checkpoint=tmp_path / "unused.ckpt",
        output_dir=tmp_path / "both-results",
        months=(7, 9),
        threshold_mps=0.0,
        batch_size=2,
        device_request="cpu",
        coordinate_space="both",
    )
    both_payload = json.loads(both_paths["json"].read_text(encoding="utf-8"))
    assert both_payload["metadata"]["coordinate_space"] == "both"
    assert set(both_payload["coordinate_space_results"]) == {
        "target_normalized",
        "physical",
    }
    with both_paths["csv"].open(newline="", encoding="utf-8") as handle:
        both_rows = list(csv.DictReader(handle))
    assert {row["coordinate_space"] for row in both_rows} == {
        "target_normalized",
        "physical",
    }
