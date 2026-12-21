from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import xarray as xr

from uvdownscaler.errors import CheckpointCompatibilityError, DataValidationError
from uvdownscaler.gdex_evaluation import (
    D1CaseRecord,
    GdexMetricsAccumulator,
    GdexRegionAccumulator,
    StaticGrid,
    align_exact_times,
    align_static_grid_to_checkpoint,
    case_record_to_dict,
    compare_gdex_paired_metrics,
    interpolate_gdex_reference,
    interpolate_uv_fields,
    load_gdex_reference,
    load_static_grid,
    select_d1_representative_cases,
    static_grid_fingerprint,
    summarize_sample,
    validate_checkpoint_grid,
    validate_land_sea_mask,
)


def _write_gdex(
    path: Path,
    *,
    times: list[str] | None = None,
    latitude: np.ndarray | None = None,
    longitude: np.ndarray | None = None,
    u: np.ndarray | None = None,
    v: np.ndarray | None = None,
    u_units: str | None = "m s-1",
    v_units: str | None = "m s-1",
    u_standard_name: str | None = "eastward_wind",
    v_standard_name: str | None = "northward_wind",
) -> None:
    time_values = np.asarray(
        times or ["2023-11-01T00:00:00", "2023-11-01T06:00:00"],
        dtype="datetime64[ns]",
    )
    latitude = np.asarray([2.0, 1.0, 0.0], dtype=np.float64) if latitude is None else latitude
    longitude = np.asarray([0.0, 1.0, 2.0], dtype=np.float64) if longitude is None else longitude
    if u is None:
        u = np.broadcast_to(
            latitude[None, :, None] * 10.0 + longitude[None, None, :],
            (time_values.size, latitude.size, longitude.size),
        ).astype(np.float32)
    if v is None:
        v = np.broadcast_to(
            -latitude[None, :, None] + longitude[None, None, :] * 0.5,
            (time_values.size, latitude.size, longitude.size),
        ).astype(np.float32)
    data_vars: dict[str, Any] = {}
    for name, values, units, standard_name in (
        ("u10", u, u_units, u_standard_name),
        ("v10", v, v_units, v_standard_name),
    ):
        attrs: dict[str, str] = {}
        if units is not None:
            attrs["units"] = units
        if standard_name is not None:
            attrs["standard_name"] = standard_name
        data_vars[name] = (("time", "latitude", "longitude"), values, attrs)
    xr.Dataset(
        data_vars,
        coords={"time": time_values, "latitude": latitude, "longitude": longitude},
    ).to_netcdf(path, engine="netcdf4")


def _write_static(
    path: Path,
    *,
    lat: np.ndarray | None = None,
    lon: np.ndarray | None = None,
    mask: np.ndarray | None = None,
) -> None:
    latitude = np.asarray([2.0, 1.5, 1.0, 0.5, 0.0]) if lat is None else lat
    longitude = np.asarray([0.0, 0.5, 1.0, 1.5, 2.0]) if lon is None else lon
    if mask is None:
        mask = np.zeros((latitude.size, longitude.size), dtype=np.float32)
        mask[:, :2] = 1.0
        mask[0, 0] = -1.0
    xr.Dataset(
        {
            "land_sea_mask": (("lat", "lon"), mask.astype(np.float32)),
            "elevation": (
                ("lat", "lon"),
                np.zeros((latitude.size, longitude.size), dtype=np.float32),
            ),
        },
        coords={"lat": latitude, "lon": longitude},
    ).to_netcdf(path, engine="netcdf4")


def test_load_gdex_reference_validates_units_direction_and_unique_time(tmp_path: Path) -> None:
    path = tmp_path / "gdex.nc"
    _write_gdex(path)
    reference = load_gdex_reference(path)
    assert reference.u10.shape == (2, 3, 3)
    assert reference.times.dtype == np.dtype("datetime64[ns]")

    bad_unit = tmp_path / "bad-unit.nc"
    _write_gdex(bad_unit, u_units="km h-1")
    with pytest.raises(DataValidationError, match="wind speed units"):
        load_gdex_reference(bad_unit)

    bad_direction = tmp_path / "bad-direction.nc"
    _write_gdex(bad_direction, v_standard_name="eastward_wind")
    with pytest.raises(DataValidationError, match="northward_wind"):
        load_gdex_reference(bad_direction)

    duplicate = tmp_path / "duplicate.nc"
    _write_gdex(
        duplicate,
        times=["2023-11-01T00:00:00", "2023-11-01T00:00:00"],
    )
    with pytest.raises(DataValidationError, match="duplicate"):
        load_gdex_reference(duplicate)


def test_bilinear_interpolation_preserves_physical_components_and_descending_lat() -> None:
    source_lat = np.asarray([2.0, 1.0, 0.0])
    source_lon = np.asarray([0.0, 1.0, 2.0])
    lat_grid, lon_grid = np.meshgrid(source_lat, source_lon, indexing="ij")
    u = (lat_grid * 10.0 + lon_grid)[None, ...]
    v = (-lat_grid + lon_grid * 0.5)[None, ...]
    target_lat = np.asarray([1.5, 0.0])
    target_lon = np.asarray([0.5, 2.0])

    u_result, v_result, valid = interpolate_uv_fields(
        u, v, source_lat, source_lon, target_lat, target_lon
    )
    expected_lat, expected_lon = np.meshgrid(target_lat, target_lon, indexing="ij")
    np.testing.assert_allclose(u_result[0], expected_lat * 10.0 + expected_lon, atol=1e-6)
    np.testing.assert_allclose(v_result[0], -expected_lat + expected_lon * 0.5, atol=1e-6)
    assert valid[0].all()


def test_interpolation_marks_cell_invalid_when_any_of_four_corners_is_missing() -> None:
    source_lat = np.asarray([2.0, 1.0, 0.0])
    source_lon = np.asarray([0.0, 1.0, 2.0])
    u = np.full((1, 3, 3), 1.0, dtype=np.float32)
    v = np.full((1, 3, 3), 2.0, dtype=np.float32)
    u[0, 2, 0] = np.nan
    targets_lat = np.asarray([1.5, 0.5])
    targets_lon = np.asarray([0.5, 1.5])

    u_result, v_result, valid = interpolate_uv_fields(
        u, v, source_lat, source_lon, targets_lat, targets_lon
    )
    assert not valid[0, 1, 0]
    assert np.isnan(u_result[0, 1, 0])
    assert np.isnan(v_result[0, 1, 0])
    assert valid[0, 0, 0]
    assert valid[0, 0, 1]


def test_interpolation_rejects_extrapolation_and_nonuniform_source_axis() -> None:
    field = np.ones((1, 3, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="extrapolation is forbidden"):
        interpolate_uv_fields(field, field, [2, 1, 0], [0, 1, 2], [2.1], [1.0])
    with pytest.raises(ValueError, match="uniform spacing"):
        interpolate_uv_fields(
            np.ones((1, 3, 3)), np.ones((1, 3, 3)), [3.0, 1.0, 0.0], [0, 1, 2], [1.0], [1.0]
        )
    with pytest.raises(ValueError, match="unique"):
        interpolate_uv_fields(
            np.ones((1, 3, 3)), np.ones((1, 3, 3)), [2, 1, 0], [0, 1, 1], [1.0], [1.0]
        )


def test_interpolate_gdex_reference_uses_only_selected_times(tmp_path: Path) -> None:
    path = tmp_path / "gdex.nc"
    _write_gdex(path)
    reference = load_gdex_reference(path)
    field = interpolate_gdex_reference(
        reference,
        np.asarray([1.5, 0.5]),
        np.asarray([0.5, 1.5]),
        time_indices=np.asarray([1]),
    )
    np.testing.assert_array_equal(
        field.times, np.asarray(["2023-11-01T06:00:00"], dtype="datetime64[ns]")
    )
    assert field.u10.shape == (1, 2, 2)
    with pytest.raises(ValueError, match="duplicates"):
        interpolate_gdex_reference(reference, [1.0], [1.0], time_indices=[0, 0])


def test_nearest_boundary_mode_extends_edge_columns_without_changing_interior() -> None:
    source_lat = np.asarray([2.0, 1.0, 0.0])
    source_lon = np.asarray([0.0, 1.0, 2.0])
    source = np.asarray([[0.0, 10.0, 20.0], [1.0, 11.0, 21.0], [2.0, 12.0, 22.0]])
    target_lat = np.asarray([1.5])
    target_lon = np.asarray([-0.25, 0.5, 2.25])

    with pytest.raises(ValueError, match="extrapolation is forbidden"):
        interpolate_uv_fields(
            source[None, ...], source[None, ...], source_lat, source_lon, target_lat, target_lon
        )
    u_result, v_result, valid = interpolate_uv_fields(
        source[None, ...],
        (source + 100.0)[None, ...],
        source_lat,
        source_lon,
        target_lat,
        target_lon,
        boundary_mode="nearest",
    )
    np.testing.assert_allclose(u_result[0, 0], [0.5, 5.5, 20.5], atol=1e-6)
    np.testing.assert_allclose(v_result[0, 0], [100.5, 105.5, 120.5], atol=1e-6)
    assert valid.all()

    interior_u, _, _ = interpolate_uv_fields(
        source[None, ...],
        (source + 100.0)[None, ...],
        source_lat,
        source_lon,
        target_lat,
        np.asarray([0.5]),
        boundary_mode="nearest",
    )
    assert interior_u[0, 0, 0] == pytest.approx(5.5)


def test_gdex_interpolation_records_nearest_boundary_extensions(tmp_path: Path) -> None:
    path = tmp_path / "gdex.nc"
    _write_gdex(path)
    reference = load_gdex_reference(path)
    field = interpolate_gdex_reference(
        reference,
        np.asarray([1.5]),
        np.asarray([-0.25, 1.0, 2.25]),
        time_indices=np.asarray([0]),
        boundary_mode="nearest",
    )
    assert field.boundary_mode == "nearest"
    assert field.boundary_extension["latitude"]["outside_points"] == 0
    assert field.boundary_extension["longitude"]["below_source_points"] == 1
    assert field.boundary_extension["longitude"]["above_source_points"] == 1
    assert field.boundary_extension["longitude"]["outside_points"] == 2
    assert field.valid.all()


def test_load_static_grid_mask_contract_and_fingerprint(tmp_path: Path) -> None:
    path = tmp_path / "fj_HR_new.nc"
    _write_static(path)
    grid = load_static_grid(path)
    assert grid.land_sea_mask.dtype == np.int8
    assert set(np.unique(grid.land_sea_mask).tolist()) == {-1, 0, 1}
    fingerprint = static_grid_fingerprint(grid)
    assert len(fingerprint) == 64

    changed = StaticGrid(
        path=grid.path,
        latitude=grid.latitude,
        longitude=grid.longitude,
        land_sea_mask=grid.land_sea_mask.copy(),
    )
    changed.land_sea_mask[2, 2] = 1
    assert static_grid_fingerprint(changed) != fingerprint

    invalid_path = tmp_path / "invalid-mask.nc"
    _write_static(
        invalid_path,
        mask=np.asarray([[0.0, 1.0], [2.0, -1.0]]),
        lat=np.asarray([1.0, 0.0]),
        lon=np.asarray([0.0, 1.0]),
    )
    with pytest.raises(DataValidationError, match="may contain only"):
        load_static_grid(invalid_path)
    with pytest.raises(DataValidationError, match="non-finite"):
        validate_land_sea_mask([[0.0, np.nan], [1.0, -1.0]])


def test_exact_time_intersection_excludes_nonmatching_hours_and_reports_counts() -> None:
    alignment = align_exact_times(
        np.asarray(
            [
                "2023-11-01T12:00:00",
                "2023-10-31T18:00:00",
                "2023-11-01T06:00:00",
                "2023-11-01T00:00:00",
            ],
            dtype="datetime64[h]",
        ),
        np.asarray(
            ["2023-11-01T06:00:00", "2023-11-01T00:00:00", "2023-11-01T01:00:00"],
            dtype="datetime64[h]",
        ),
        "2023-11-01T00:00:00Z",
        "2023-11-02T00:00:00Z",
    )
    np.testing.assert_array_equal(
        alignment.matched_times,
        np.asarray(["2023-11-01T00:00:00", "2023-11-01T06:00:00"], dtype="datetime64[ns]"),
    )
    assert alignment.gdex_original_indices.tolist() == [3, 2, 0]
    assert alignment.model_original_indices.tolist() == [1, 2, 0]
    assert alignment.matched_gdex_indices.tolist() == [3, 2]
    assert alignment.matched_model_indices.tolist() == [1, 0]
    summary = alignment.summary()
    assert summary["gdex_times_in_window"] == 3
    assert summary["model_times_in_window"] == 3
    assert summary["matched_times"] == 2
    assert summary["gdex_only_times"] == 1
    assert summary["model_only_times"] == 1
    assert summary["temporal_interpolation"] is False


def test_exact_time_alignment_rejects_duplicate_times_and_bad_bounds() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        align_exact_times(
            ["2023-11-01T00:00:00", "2023-11-01T00:00:00"],
            ["2023-11-01T00:00:00"],
            "2023-11-01",
            "2023-11-02",
        )
    with pytest.raises(ValueError, match="earlier"):
        align_exact_times([], [], "2023-11-02", "2023-11-01")


def _metrics_sample() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    prediction = np.asarray(
        [
            [
                [[0.0, 1.0, 99.0], [0.0, -90.0, 99.0]],
                [[0.0, 0.0, 99.0], [0.0, 0.0, 99.0]],
            ]
        ],
        dtype=np.float64,
    )
    target = np.asarray(
        [
            [
                [[3.0, 0.0, 99.0], [4.0, 0.0, 99.0]],
                [[4.0, 1.0, 99.0], [0.0, 1.0, 99.0]],
            ]
        ],
        dtype=np.float64,
    )
    mask = np.asarray([[1, 0, -1], [0, 0, -1]], dtype=np.int8)
    return prediction, target, mask


def test_metrics_pool_common_cells_with_mask_and_circular_direction() -> None:
    prediction, target, mask = _metrics_sample()
    accumulator = GdexMetricsAccumulator(wind_direction_min_speed=0.5)
    accumulator.add(
        prediction,
        target,
        mask,
        ["2023-11-01T00:00:00"],
    )
    result = accumulator.result()
    all_metrics = result["metrics"]["all"]
    assert all_metrics["samples"] == 1
    assert all_metrics["cells"] == 4
    assert all_metrics["direction_cells"] == 4
    assert all_metrics["vector_rmse"] == pytest.approx(
        math.sqrt((25.0 + 2.0 + 16.0 + 8101.0) / 4.0)
    )
    assert all_metrics["wind_speed_rmse"] == pytest.approx(
        math.sqrt((25.0 + 0.0 + 16.0 + 7921.0) / 4.0)
    )
    assert result["metrics"]["land"]["cells"] == 1
    assert result["metrics"]["sea"]["cells"] == 3
    assert "-1" not in all_metrics


def test_direction_threshold_uses_truth_speed_and_wraps_at_zero_degrees() -> None:
    prediction = np.asarray([[[[0.0, 1.0]], [[1.0, 0.0]]]], dtype=np.float64)
    angle = math.radians(359.0)
    target = np.asarray(
        [[[[1.0, math.cos(angle)]], [[0.0, math.sin(angle)]]]],
        dtype=np.float64,
    )
    accumulator = GdexRegionAccumulator(wind_direction_min_speed=0.5)
    accumulator.add(prediction, target, np.ones((1, 1, 2), dtype=bool))
    result = accumulator.result()
    assert result["direction_cells"] == 2
    expected_rmse = math.sqrt(((90.0**2) + (1.0**2)) / 2.0)
    assert result["wind_direction_rmse_deg"] == pytest.approx(expected_rmse, abs=1e-5)

    no_direction = GdexRegionAccumulator(wind_direction_min_speed=0.5)
    no_direction.add(
        np.zeros((1, 2, 1, 1)),
        np.ones((1, 2, 1, 1)) * 0.1,
        np.ones((1, 1, 1), dtype=bool),
    )
    no_direction_result = no_direction.result()
    assert no_direction_result["cells"] == 1
    assert no_direction_result["wind_direction_rmse_deg"] is None


def test_monthly_accumulation_and_paired_comparison_reconcile_denominators() -> None:
    deterministic = GdexMetricsAccumulator()
    diffusion = GdexMetricsAccumulator()
    target = np.ones((2, 2, 1, 2), dtype=np.float64)
    mask = np.asarray([[1, 0]], dtype=np.int8)
    timestamps = ["2023-11-30T18:00:00", "2023-12-01T00:00:00"]
    deterministic.add(target, target, mask, timestamps)
    diffusion.add(target * 2.0, target, mask, timestamps)

    deterministic_result = deterministic.result()
    diffusion_result = diffusion.result()
    assert deterministic_result["samples"] == 2
    assert deterministic_result["monthly"]["2023-11"]["samples"] == 1
    assert deterministic_result["monthly"]["2023-12"]["samples"] == 1
    comparison = compare_gdex_paired_metrics(deterministic_result, diffusion_result)
    assert comparison["paired_samples"] == 2
    speed_delta = comparison["regions"]["all"]["wind_speed_rmse"]
    assert speed_delta["deterministic"] == pytest.approx(0.0)
    assert speed_delta["diffusion"] == pytest.approx(math.sqrt(2.0))
    assert speed_delta["delta_diffusion_minus_deterministic"] == pytest.approx(math.sqrt(2.0))
    assert speed_delta["percent_change"] is None

    mismatched = GdexMetricsAccumulator()
    mismatched.add(target[:1], target[:1], mask, timestamps[:1])
    with pytest.raises(ValueError, match="same samples"):
        compare_gdex_paired_metrics(deterministic_result, mismatched.result())


def test_shared_validity_keeps_paired_region_denominators_identical() -> None:
    target = np.ones((1, 2, 2, 2), dtype=np.float64)
    deterministic_prediction = target.copy()
    diffusion_prediction = target.copy()
    diffusion_prediction[0, 0, 0, 1] = np.nan
    mask = np.asarray([[1, 0], [0, 1]], dtype=np.int8)
    shared = np.isfinite(diffusion_prediction).all(axis=1) & (mask[None, ...] >= 0)

    deterministic = GdexMetricsAccumulator()
    diffusion = GdexMetricsAccumulator()
    deterministic.add(
        deterministic_prediction,
        target,
        mask,
        ["2023-11-01T00:00:00"],
        shared_validity=shared,
    )
    diffusion.add(
        diffusion_prediction,
        target,
        mask,
        ["2023-11-01T00:00:00"],
        shared_validity=shared,
    )
    det_result = deterministic.result()
    diff_result = diffusion.result()
    for region in ("all", "land", "sea"):
        assert det_result["metrics"][region]["cells"] == diff_result["metrics"][region]["cells"]
        assert (
            det_result["metrics"][region]["direction_cells"]
            == diff_result["metrics"][region]["direction_cells"]
        )
    assert det_result["metrics"]["all"]["cells"] == 3


def test_summarize_sample_and_d1_only_case_selection() -> None:
    prediction = np.zeros((2, 1, 2), dtype=np.float64)
    target = np.ones((2, 1, 2), dtype=np.float64)
    mask = np.asarray([[1, 0]], dtype=np.int8)
    summary = summarize_sample(prediction, target, mask)
    assert summary.valid_cells == 2
    assert summary.vector_rmse == pytest.approx(math.sqrt(2.0))
    assert summary.wind_speed_rmse == pytest.approx(math.sqrt(2.0))
    assert summary.mean_truth_speed == pytest.approx(math.sqrt(2.0))

    records = [
        D1CaseRecord(0, np.datetime64("2023-11-01T00:00:00", "ns"), 3.0, 2.0),
        D1CaseRecord(1, np.datetime64("2023-11-01T06:00:00", "ns"), 1.0, 10.0),
        D1CaseRecord(2, np.datetime64("2023-11-01T12:00:00", "ns"), 5.0, 4.0),
        D1CaseRecord(3, np.datetime64("2023-11-01T18:00:00", "ns"), 2.0, 8.0),
    ]
    selected = select_d1_representative_cases(records)
    assert selected["typical"].index == 0
    assert selected["best"].index == 1
    assert selected["worst"].index == 2
    assert selected["high_wind"].index == 1
    assert case_record_to_dict(selected["best"])["timestamp"] == "2023-11-01T06:00:00"


def test_case_selection_uses_timestamp_tie_break_and_rejects_duplicates() -> None:
    records = [
        D1CaseRecord(9, np.datetime64("2023-11-02T00:00:00", "ns"), 2.0, 3.0),
        D1CaseRecord(1, np.datetime64("2023-11-01T00:00:00", "ns"), 2.0, 3.0),
    ]
    selected = select_d1_representative_cases(records)
    assert selected["typical"].index == 1
    assert selected["best"].index == 1
    assert selected["worst"].index == 1
    with pytest.raises(ValueError, match="Duplicate"):
        select_d1_representative_cases([records[0], records[0]])
    with pytest.raises(ValueError, match="empty"):
        select_d1_representative_cases([])


def test_checkpoint_grid_must_exactly_match_static_file(tmp_path: Path) -> None:
    path = tmp_path / "fj_HR_new.nc"
    _write_static(path)
    grid = load_static_grid(path)
    ascending_latitude = grid.latitude[::-1].copy()
    payload = {
        "grid": {
            "shape": [grid.latitude.size, grid.longitude.size],
            "latitude": torch.tensor(ascending_latitude),
            "longitude": torch.tensor(grid.longitude.copy()),
        }
    }
    aligned = align_static_grid_to_checkpoint(grid, payload)
    validate_checkpoint_grid(payload, aligned)
    np.testing.assert_array_equal(aligned.latitude, ascending_latitude)
    np.testing.assert_array_equal(aligned.land_sea_mask, grid.land_sea_mask[::-1])

    shifted = {
        "grid": {
            "shape": payload["grid"]["shape"],
            "latitude": ascending_latitude + 0.01,
            "longitude": aligned.longitude,
        }
    }
    with pytest.raises(DataValidationError, match="aligned one-to-one"):
        align_static_grid_to_checkpoint(grid, shifted)
    wrong_shape = {
        "grid": {
            "shape": [1, grid.longitude.size],
            "latitude": ascending_latitude,
            "longitude": aligned.longitude,
        }
    }
    with pytest.raises(CheckpointCompatibilityError, match="do not match declared shape"):
        align_static_grid_to_checkpoint(grid, wrong_shape)
    with pytest.raises(CheckpointCompatibilityError, match="do not exactly match"):
        validate_checkpoint_grid(payload, grid)
