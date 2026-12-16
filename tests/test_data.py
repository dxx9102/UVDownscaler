from __future__ import annotations

import math
import os
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch
import xarray as xr
from conftest import create_synthetic_data

import uvdownscaler.data as data_module
from uvdownscaler.config import ProjectConfig
from uvdownscaler.data import (
    TIME_FEATURE_ORDER,
    TIME_FEATURE_VERSION,
    NetCDFCatalog,
    UVDownscalerDataset,
    _WorkerFiles,
    compute_training_statistics,
    data_contract,
    load_statistics,
    periodic_time_features,
    save_statistics,
)
from uvdownscaler.errors import DataValidationError, MissingDataError
from uvdownscaler.training import unnormalize_wind


def test_split_cross_year_and_2024_intersection(project_config: ProjectConfig) -> None:
    catalog = NetCDFCatalog(project_config)
    assert len(catalog.times_for_split("train")) == 2
    assert len(catalog.times_for_split("val")) == 4
    assert catalog.times_for_split("test") == [np.datetime64("2024-01-01T02:00", "h")]
    assert catalog.times_for_split("val")[0] == np.datetime64("2023-01-01T00:00", "h")
    assert catalog.shape == (9, 15)


def test_dataset_channels_and_normalization(project_config: ProjectConfig) -> None:
    catalog = NetCDFCatalog(project_config)
    statistics = compute_training_statistics(catalog)
    sample = UVDownscalerDataset(catalog, "train", statistics)[0]
    assert sample["wind"].shape == (3, 2, 9, 15)
    assert sample["terrain"].shape == (1, 9, 15)
    assert sample["mask"].shape == (1, 9, 15)
    assert sample["target"].shape == (2, 9, 15)
    assert sample["time_features"].shape == (4,)
    assert sample["time_features"].dtype == torch.float32
    np.testing.assert_array_equal(
        sample["time_features"].numpy(), periodic_time_features(catalog.times_for_split("train")[0])
    )
    assert torch.all((sample["mask"] == 0.0) | (sample["mask"] == 1.0))
    assert not np.allclose(sample["baseline"].numpy(), sample["wind"][2].numpy())
    np.testing.assert_array_equal(sample["terrain"].numpy()[:, sample["mask"].numpy()[0] == 0], 0.0)
    restored = unnormalize_wind(sample["target"].unsqueeze(0), statistics)
    np.testing.assert_allclose(
        restored[0].numpy(), sample["raw_target"].numpy(), rtol=1e-5, atol=1e-5
    )
    input_mean = np.asarray(
        [statistics.input_wind.u_mean, statistics.input_wind.v_mean], dtype=np.float32
    )[:, None, None]
    input_std = np.asarray(
        [statistics.input_wind.u_std, statistics.input_wind.v_std], dtype=np.float32
    )[:, None, None]
    target_mean = np.asarray(
        [statistics.target_wind.u_mean, statistics.target_wind.v_mean], dtype=np.float32
    )[:, None, None]
    target_std = np.asarray(
        [statistics.target_wind.u_std, statistics.target_wind.v_std], dtype=np.float32
    )[:, None, None]
    np.testing.assert_allclose(
        sample["wind"][2].numpy(),
        (sample["raw_baseline"].numpy() - input_mean) / input_std,
    )
    np.testing.assert_allclose(
        sample["baseline"].numpy(),
        (sample["raw_baseline"].numpy() - target_mean) / target_std,
    )
    np.testing.assert_allclose(
        sample["target"].numpy(),
        (sample["raw_target"].numpy() - target_mean) / target_std,
    )


def test_dataloader_batches_fixed_channel_contract(project_config: ProjectConfig) -> None:
    from torch.utils.data import DataLoader

    catalog = NetCDFCatalog(project_config)
    statistics = compute_training_statistics(catalog)
    dataset = UVDownscalerDataset(catalog, "val", statistics)
    batch = next(iter(DataLoader(dataset, batch_size=2)))
    assert batch["wind"].shape == (2, 3, 2, 9, 15)
    assert batch["target"].shape == (2, 2, 9, 15)
    assert batch["time_features"].shape == (2, 4)
    assert batch["time_features"].dtype == torch.float32
    assert not torch.equal(batch["baseline"], batch["wind"][:, 2])


def test_low_res_cache_preserves_dataset_outputs(project_config: ProjectConfig) -> None:
    enabled_config = deepcopy(project_config)
    enabled_config.data.cache_low_res = True
    enabled_catalog = NetCDFCatalog(enabled_config)
    statistics = compute_training_statistics(enabled_catalog)
    enabled_sample = UVDownscalerDataset(enabled_catalog, "val", statistics)[1]

    project_config.data.cache_low_res = False
    disabled_catalog = NetCDFCatalog(project_config)
    disabled_dataset = UVDownscalerDataset(disabled_catalog, "val", statistics)
    disabled_sample = disabled_dataset[1]
    assert disabled_dataset._worker_files().low_res_series == {}

    assert enabled_sample.keys() == disabled_sample.keys()
    for key in enabled_sample:
        assert torch.equal(enabled_sample[key], disabled_sample[key]), key


def test_high_res_cache_preserves_dataset_outputs(project_config: ProjectConfig) -> None:
    enabled_config = deepcopy(project_config)
    enabled_config.data.cache_high_res = True
    enabled_catalog = NetCDFCatalog(enabled_config)
    statistics = compute_training_statistics(enabled_catalog)
    enabled_dataset = UVDownscalerDataset(enabled_catalog, "val", statistics)
    enabled_sample = enabled_dataset[1]

    high_variables = set(enabled_config.data.high_res_variables)
    assert {(path.name, variable) for path, variable in enabled_catalog._high_res_cache} == {
        ("uv10_2023_clipped_HR.nc", variable) for variable in high_variables
    }

    project_config.data.cache_high_res = False
    disabled_catalog = NetCDFCatalog(project_config)
    disabled_dataset = UVDownscalerDataset(disabled_catalog, "val", statistics)
    disabled_sample = disabled_dataset[1]
    assert disabled_catalog._high_res_cache == {}

    assert enabled_sample.keys() == disabled_sample.keys()
    for key in enabled_sample:
        assert torch.equal(enabled_sample[key], disabled_sample[key]), key


def test_test_split_cache_can_be_preloaded_after_limit(project_config: ProjectConfig) -> None:
    catalog = NetCDFCatalog(project_config)
    dataset = UVDownscalerDataset(catalog, "test")
    dataset.times = dataset.times[:1]
    catalog.ensure_high_res_cached(dataset.times)

    assert {path.name for path, _ in catalog._high_res_cache} == {"uv10_2024_clipped_HR.nc"}
    for variable in project_config.data.high_res_variables:
        path, _ = catalog.high_time_locations[dataset.times[0]]
        assert catalog._high_res_cache[(path, variable)].shape[0] == 2
    assert dataset[0]["raw_target"].shape == (2, *catalog.shape)


def test_test_split_cache_disabled_keeps_lazy_path(project_config: ProjectConfig) -> None:
    project_config.data.cache_high_res = False
    catalog = NetCDFCatalog(project_config)
    dataset = UVDownscalerDataset(catalog, "test")
    catalog.ensure_high_res_cached(dataset.times[:1])
    assert catalog._high_res_cache == {}


def test_high_res_parent_cache_hit_does_not_open_worker_dataset(
    project_config: ProjectConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog = NetCDFCatalog(project_config)
    UVDownscalerDataset(catalog, "train")
    timestamp = catalog.times_for_split("train")[0]
    path, time_index = catalog.high_time_locations[timestamp]
    variable = project_config.data.high_res_variables[0]
    files = _WorkerFiles()

    def fail_get(worker_path: Path) -> xr.Dataset:
        raise AssertionError(f"cache hit unexpectedly opened {worker_path}")

    monkeypatch.setattr(files, "get", fail_get)
    try:
        cached = catalog._high_res_cache[(path, variable)][time_index]
        actual = catalog._slice_field(files, path, variable, time_index)
        np.testing.assert_array_equal(actual, cached)
        assert files.datasets == {}
    finally:
        files.close()


def test_high_res_cache_slice_shape_and_finite_validation(
    project_config: ProjectConfig,
) -> None:
    catalog = NetCDFCatalog(project_config)
    dataset = UVDownscalerDataset(catalog, "train")
    timestamp = dataset.times[0]
    path, time_index = catalog.high_time_locations[timestamp]
    variable = project_config.data.high_res_variables[0]
    cache_key = (path, variable)
    cached = catalog._high_res_cache[cache_key]
    files = _WorkerFiles()
    try:
        catalog._high_res_cache[cache_key] = np.zeros((1, 1, 1), dtype=np.float32)
        with pytest.raises(DataValidationError, match="slice shape"):
            catalog._slice_field(files, path, variable, time_index)

        invalid = cached.copy()
        invalid[time_index, 0, 0] = np.nan
        catalog._high_res_cache[cache_key] = invalid
        with pytest.raises(MissingDataError, match="non-finite"):
            catalog._slice_field(files, path, variable, time_index)
    finally:
        files.close()


def test_fit_preloads_only_train_and_validation_high_res_files(
    project_config: ProjectConfig, caplog: pytest.LogCaptureFixture
) -> None:
    from uvdownscaler.training import UVDataModule

    statistics = compute_training_statistics(NetCDFCatalog(project_config))
    datamodule = UVDataModule(project_config, statistics)
    caplog.set_level("INFO", logger="uvdownscaler.data")
    datamodule.setup("fit")
    assert datamodule.catalog is not None
    assert datamodule.test_dataset is None

    cached_paths = {path.name for path, _ in datamodule.catalog._high_res_cache}
    assert cached_paths == {"uv10_2022_clipped_HR.nc", "uv10_2023_clipped_HR.nc"}
    assert "uv10_2024_clipped_HR.nc" not in cached_paths
    summaries = [
        record.message
        for record in caplog.records
        if record.message.startswith("High-resolution target cache ready:")
    ]
    assert len(summaries) == 1

    datamodule.setup("fit")
    assert (
        len(
            [
                record.message
                for record in caplog.records
                if record.message.startswith("High-resolution target cache ready:")
            ]
        )
        == 1
    )


def test_low_res_cache_is_lazy_and_excludes_high_res(
    project_config: ProjectConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    catalog = NetCDFCatalog(project_config)
    files = _WorkerFiles()
    original_load = catalog._load_low_res_series
    load_calls = 0

    def counted_load(*args, **kwargs):
        nonlocal load_calls
        load_calls += 1
        return original_load(*args, **kwargs)

    monkeypatch.setattr(catalog, "_load_low_res_series", counted_load)
    try:
        low_time = catalog.times_for_split("val")[0]
        low_path, low_index = catalog.low_time_locations[low_time]
        variable = project_config.data.low_res_variables[0]
        assert files.low_res_series == {}

        first = catalog._slice_field(files, low_path, variable, low_index)
        assert (low_path, variable) in files.low_res_series
        second = catalog._slice_field(files, low_path, variable, low_index)
        assert load_calls == 1
        np.testing.assert_array_equal(first, second)

        high_path, high_index = catalog.high_time_locations[low_time]
        high_variable = project_config.data.high_res_variables[0]
        catalog._slice_field(files, high_path, high_variable, high_index)
        assert not any(path == high_path for path, _ in files.low_res_series)
    finally:
        files.close()


def test_static_fields_are_aligned_once(
    project_config: ProjectConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog = NetCDFCatalog(project_config)
    files = _WorkerFiles()
    original = data_module._static_coordinate_indices
    alignment_calls = 0

    def counted_alignment(*args, **kwargs):
        nonlocal alignment_calls
        alignment_calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(data_module, "_static_coordinate_indices", counted_alignment)
    try:
        first = catalog._load_static_field(files, "elevation")
        assert alignment_calls == 2
        second = catalog._load_static_field(files, "elevation")
        assert alignment_calls == 2
        assert second is first
    finally:
        files.close()


def test_worker_cache_clears_on_close_and_pid_change(project_config: ProjectConfig) -> None:
    catalog = NetCDFCatalog(project_config)
    files = _WorkerFiles()
    low_time = catalog.times_for_split("val")[0]
    low_path, low_index = catalog.low_time_locations[low_time]
    variable = project_config.data.low_res_variables[0]

    catalog._slice_field(files, low_path, variable, low_index)
    catalog._load_static_field(files, "elevation")
    assert files.low_res_series
    assert files.static_fields

    files.close()
    assert files.datasets == {}
    assert files.low_res_series == {}
    assert files.static_fields == {}

    stale_low_values = np.full(catalog.shape, -999.0, dtype=np.float32)
    stale_static_values = np.full(catalog.shape, -999.0, dtype=np.float32)
    files.low_res_series[(low_path, variable)] = stale_low_values
    files.static_fields[(catalog.static_file, "elevation")] = stale_static_values
    files.pid -= 1

    rebuilt_low = catalog._slice_field(files, low_path, variable, low_index)
    rebuilt_static = catalog._load_static_field(files, "elevation")
    assert rebuilt_low is not stale_low_values
    assert rebuilt_static is not stale_static_values
    assert files.low_res_series[(low_path, variable)] is not stale_low_values
    assert files.static_fields[(catalog.static_file, "elevation")] is not stale_static_values
    files.close()


def test_periodic_time_features_known_values_and_calendar_length(
    project_config: ProjectConfig,
) -> None:
    timestamp = np.datetime64("2024-12-31T12:30:15.500000")
    hours = 12.0 + 30.0 / 60.0 + 15.5 / 3600.0
    time_angle = 2.0 * math.pi * hours / 24.0
    day_position = (365.0 + hours / 24.0) / 366.0
    expected = np.asarray(
        [
            math.sin(time_angle),
            math.cos(time_angle),
            math.sin(2.0 * math.pi * day_position),
            math.cos(2.0 * math.pi * day_position),
        ],
        dtype=np.float32,
    )
    features = periodic_time_features(timestamp)
    assert features.dtype == np.float32
    np.testing.assert_allclose(features, expected, rtol=1e-6, atol=1e-6)

    leap_end = periodic_time_features(np.datetime64("2024-12-31T00:00:00"))
    regular_end = periodic_time_features(np.datetime64("2023-12-31T00:00:00"))
    np.testing.assert_allclose(leap_end[2], math.sin(2.0 * math.pi * 365.0 / 366.0), atol=1e-6)
    np.testing.assert_allclose(regular_end[2], math.sin(2.0 * math.pi * 364.0 / 365.0), atol=1e-6)
    np.testing.assert_allclose(periodic_time_features(np.datetime64("2024-01-01"))[2:], [0.0, 1.0])
    contract = data_contract(project_config)
    assert contract["time_feature_version"] == TIME_FEATURE_VERSION
    assert contract["time_feature_order"] == TIME_FEATURE_ORDER


def test_data_contract_isolates_time_feature_order(project_config: ProjectConfig) -> None:
    contract = data_contract(project_config)
    contract["time_feature_order"].reverse()
    assert TIME_FEATURE_ORDER == [
        "sin_time_of_day",
        "cos_time_of_day",
        "sin_day_position",
        "cos_day_position",
    ]
    assert data_contract(project_config)["time_feature_order"] == TIME_FEATURE_ORDER


def test_catalog_preserves_subhour_target_time(project_config: ProjectConfig) -> None:
    catalog = NetCDFCatalog(project_config)
    timestamp = np.datetime64("2024-01-01T02:30:15")
    dataset = xr.Dataset(coords={"time": [timestamp]})
    normalized = catalog._normalize_time_coordinate(dataset, Path("in-memory.nc"))
    assert normalized[0] == timestamp


def test_training_statistics_ignore_validation_targets(tmp_path: Path) -> None:
    regular_root = tmp_path / "regular"
    altered_root = tmp_path / "altered"
    create_synthetic_data(regular_root)
    create_synthetic_data(altered_root, big_outside=True)
    from uvdownscaler.config import load_config

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "data:\n  root: ${UVDOWNSCALER_DATA_ROOT}\n  static_file: fj_HR.nc\n  static_feature_set: terrain-mask-v1\nsplit:\n  train_years: [2022]\n  val_years: [2023]\n  test_years: [2024]\ntraining:\n  accelerator: cpu\n  precision: 32-true\n",
        encoding="utf-8",
    )
    regular = load_config(config_path, environ={"UVDOWNSCALER_DATA_ROOT": str(regular_root)})
    altered = load_config(config_path, environ={"UVDOWNSCALER_DATA_ROOT": str(altered_root)})
    regular_stats = compute_training_statistics(NetCDFCatalog(regular))
    altered_stats = compute_training_statistics(NetCDFCatalog(altered))
    assert regular_stats.to_dict() == altered_stats.to_dict()
    assert math.isfinite(regular_stats.target_wind.u_std)


def test_input_statistics_use_weighted_raw_history_times(project_config: ProjectConfig) -> None:
    root = Path(project_config.data.root)
    low_path = root / project_config.data.combined_low_res
    with xr.open_dataset(low_path) as dataset:
        low = dataset.load()
    u_values = np.asarray([10.0, 20.0, 30.0, 40.0], dtype=np.float32)
    v_values = np.asarray([1.0, 3.0, 5.0, 7.0], dtype=np.float32)
    low["u10"].values[:] = u_values[:, None, None, None]
    low["v10"].values[:] = v_values[:, None, None, None]
    low.to_netcdf(low_path, engine="netcdf4")

    statistics = compute_training_statistics(NetCDFCatalog(project_config))
    weights = np.asarray([1, 2, 2, 1], dtype=np.float64)
    expected_u = np.repeat(u_values, weights.astype(int))
    expected_v = np.repeat(v_values, weights.astype(int))
    np.testing.assert_allclose(statistics.input_wind.u_mean, expected_u.mean())
    np.testing.assert_allclose(statistics.input_wind.u_std, expected_u.std())
    np.testing.assert_allclose(statistics.input_wind.v_mean, expected_v.mean())
    np.testing.assert_allclose(statistics.input_wind.v_std, expected_v.std())


def test_input_statistics_accept_non_time_first_dimensions(project_config: ProjectConfig) -> None:
    root = Path(project_config.data.root)
    low_path = root / project_config.data.combined_low_res
    reference = compute_training_statistics(NetCDFCatalog(project_config))
    with xr.open_dataset(low_path) as dataset:
        low = dataset.load()
    low["u10"] = low["u10"].transpose("height", "time", "lat", "lon")
    low["v10"] = low["v10"].transpose("height", "time", "lat", "lon")
    low.to_netcdf(low_path, engine="netcdf4")
    statistics = compute_training_statistics(NetCDFCatalog(project_config))
    assert statistics.input_wind == reference.input_wind


def test_statistics_cache_roundtrip_and_provenance(
    tmp_path: Path, project_config: ProjectConfig
) -> None:
    project_config.data.statistics_file = str(tmp_path / "stats.json")
    catalog = NetCDFCatalog(project_config)
    statistics = compute_training_statistics(catalog)
    destination = save_statistics(catalog, statistics)
    assert destination.is_file()
    loaded = load_statistics(catalog)
    assert loaded is not None
    assert loaded.to_dict() == statistics.to_dict()
    project_config.split.train_years = (2023,)
    with pytest.raises(DataValidationError, match="provenance"):
        load_statistics(NetCDFCatalog(project_config))


@pytest.mark.parametrize("malformed", ["[]", '"statistics"'])
def test_statistics_cache_rejects_non_object_json(
    tmp_path: Path, project_config: ProjectConfig, malformed: str
) -> None:
    project_config.data.statistics_file = str(tmp_path / "stats.json")
    Path(project_config.data.statistics_file).write_text(malformed, encoding="utf-8")
    with pytest.raises(DataValidationError, match="top level"):
        load_statistics(NetCDFCatalog(project_config))


def test_statistics_provenance_tracks_only_used_files(
    tmp_path: Path, project_config: ProjectConfig
) -> None:
    project_config.data.statistics_file = str(tmp_path / "stats.json")
    catalog = NetCDFCatalog(project_config)
    save_statistics(catalog, compute_training_statistics(catalog))
    val_path = Path(project_config.data.root) / "uv10_2023_clipped_HR.nc"
    original = val_path.stat().st_mtime_ns
    val_path.touch()
    try:
        assert load_statistics(NetCDFCatalog(project_config)) is not None
    finally:
        os.utime(val_path, ns=(original, original))
    train_path = Path(project_config.data.root) / "uv10_2022_clipped_HR.nc"
    original_train = train_path.stat().st_mtime_ns
    os.utime(
        train_path,
        ns=(original_train, original_train + 1_000_000_000),
    )
    try:
        with pytest.raises(DataValidationError, match="provenance"):
            load_statistics(NetCDFCatalog(project_config))
    finally:
        os.utime(train_path, ns=(original_train, original_train))


def test_missing_target_is_rejected(tmp_path: Path) -> None:
    from uvdownscaler.config import load_config

    root = tmp_path / "missing"
    create_synthetic_data(root, missing=True)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "data:\n  root: ${UVDOWNSCALER_DATA_ROOT}\n  static_file: fj_HR.nc\n  static_feature_set: terrain-mask-v1\nsplit:\n  train_years: [2022]\n  val_years: [2023]\n  test_years: [2024]\ntraining:\n  accelerator: cpu\n  precision: 32-true\n",
        encoding="utf-8",
    )
    config = load_config(config_path, environ={"UVDOWNSCALER_DATA_ROOT": str(root)})
    catalog = NetCDFCatalog(config)
    stats = compute_training_statistics(catalog)
    dataset = UVDownscalerDataset(catalog, "test", stats)
    with pytest.raises(MissingDataError, match="non-finite"):
        _ = dataset[0]
    assert catalog.count_missing()["high_res"] == 1


def test_reverse_latitude_preserved(project_config: ProjectConfig) -> None:
    catalog = NetCDFCatalog(project_config)
    assert catalog.high_lat[0] > catalog.high_lat[-1]
    assert catalog.low_lat[0] > catalog.low_lat[-1]
    assert catalog.static_lat[0] < catalog.static_lat[-1]
    with xr.open_dataset(catalog.static_file) as dataset:
        assert dataset.lat.values[0] < dataset.lat.values[-1]


def test_static_fields_align_to_ascending_high_latitude(project_config: ProjectConfig) -> None:
    root = Path(project_config.data.root)
    for path in root.glob("*_HR.nc"):
        with xr.open_dataset(path) as dataset:
            reversed_latitude = dataset.isel(lat=slice(None, None, -1)).load()
        reversed_latitude.to_netcdf(path, engine="netcdf4")

    static_path = root / project_config.data.static_file
    with xr.open_dataset(static_path) as dataset:
        static = dataset.load()
    lat_count = static.sizes["lat"]
    lon_count = static.sizes["lon"]
    elevation = (
        np.arange(lat_count, dtype=np.float32)[:, None] * 1000.0
        + np.arange(lon_count, dtype=np.float32)[None, :]
    )
    land_sea_mask = np.broadcast_to(
        (np.arange(lat_count) % 2).astype(np.float32)[:, None],
        (lat_count, lon_count),
    ).copy()
    shifted_lon = (static.lon.values.astype(np.float64) + 3.0517578125e-6).astype(np.float32)
    static = static.assign(
        elevation=(static.elevation.dims, elevation),
        land_sea_mask=(static.land_sea_mask.dims, land_sea_mask),
    ).assign_coords(lon=shifted_lon)
    static.to_netcdf(static_path, engine="netcdf4")

    catalog = NetCDFCatalog(project_config)
    assert catalog.high_lat[0] < catalog.high_lat[-1]
    assert catalog.static_lat[0] > catalog.static_lat[-1]

    sample = UVDownscalerDataset(catalog, "train")[0]
    expected_elevation = elevation[::-1]
    expected_terrain = np.sign(expected_elevation) * np.log1p(np.abs(expected_elevation))
    expected_terrain[land_sea_mask[::-1] == 0] = 0.0
    np.testing.assert_allclose(sample["terrain"][0].numpy(), expected_terrain)
    np.testing.assert_array_equal(sample["mask"][0].numpy(), land_sea_mask[::-1])


def test_static_field_coordinate_mismatch_is_rejected(project_config: ProjectConfig) -> None:
    static_path = Path(project_config.data.root) / project_config.data.static_file
    with xr.open_dataset(static_path) as dataset:
        static = dataset.load()
    shifted_lon = static.lon.values.copy()
    shifted_lon[0] += 0.01
    static.assign_coords(lon=shifted_lon).to_netcdf(static_path, engine="netcdf4")

    with pytest.raises(DataValidationError, match="cannot be aligned one-to-one"):
        NetCDFCatalog(project_config)
