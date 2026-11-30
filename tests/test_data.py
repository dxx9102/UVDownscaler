from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
import xarray as xr
from conftest import create_synthetic_data

from uvdownscaler.config import ProjectConfig
from uvdownscaler.data import (
    TIME_FEATURE_ORDER,
    TIME_FEATURE_VERSION,
    NetCDFCatalog,
    UVDownscalerDataset,
    compute_training_statistics,
    data_contract,
    periodic_time_features,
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
    assert np.allclose(sample["baseline"].numpy(), sample["wind"][2].numpy())
    restored = unnormalize_wind(sample["target"].unsqueeze(0), statistics)
    np.testing.assert_allclose(
        restored[0].numpy(), sample["raw_target"].numpy(), rtol=1e-5, atol=1e-5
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
    assert torch.equal(batch["baseline"], batch["wind"][:, 2])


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
        "data:\n  root: ${UVDOWNSCALER_DATA_ROOT}\nsplit:\n  train_years: [2022]\n  val_years: [2023]\n  test_years: [2024]\ntraining:\n  accelerator: cpu\n  precision: 32-true\n",
        encoding="utf-8",
    )
    regular = load_config(config_path, environ={"UVDOWNSCALER_DATA_ROOT": str(regular_root)})
    altered = load_config(config_path, environ={"UVDOWNSCALER_DATA_ROOT": str(altered_root)})
    regular_stats = compute_training_statistics(NetCDFCatalog(regular))
    altered_stats = compute_training_statistics(NetCDFCatalog(altered))
    assert regular_stats.to_dict() == altered_stats.to_dict()
    assert math.isfinite(regular_stats.wind.u_std)


def test_missing_target_is_rejected(tmp_path: Path) -> None:
    from uvdownscaler.config import load_config

    root = tmp_path / "missing"
    create_synthetic_data(root, missing=True)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "data:\n  root: ${UVDOWNSCALER_DATA_ROOT}\nsplit:\n  train_years: [2022]\n  val_years: [2023]\n  test_years: [2024]\ntraining:\n  accelerator: cpu\n  precision: 32-true\n",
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
