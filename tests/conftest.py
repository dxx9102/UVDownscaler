from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr

from uvdownscaler.config import ProjectConfig, load_config


def _dataset(
    times: list[str],
    lat: np.ndarray,
    lon: np.ndarray,
    u_name: str = "u10",
    v_name: str = "v10",
    *,
    u_base: float = 1.0,
    v_base: float = 2.0,
    numeric_time: bool = False,
) -> xr.Dataset:
    time = np.asarray(times, dtype="datetime64[h]")
    lat_grid, lon_grid = np.meshgrid(lat, lon, indexing="ij")
    shape = (len(time), 1, len(lat), len(lon))
    u = np.broadcast_to((u_base + lat_grid * 0.1 + lon_grid * 0.01)[None, None], shape).copy()
    v = np.broadcast_to((v_base - lat_grid * 0.05 + lon_grid * 0.02)[None, None], shape).copy()
    if numeric_time:
        days = time.astype("datetime64[D]")
        day_labels = np.asarray([str(value).replace("-", "") for value in days], dtype=np.float64)
        hours = (time - days).astype("timedelta64[h]").astype(np.float64)
        time_coordinate: Any = xr.Variable(
            ("time",),
            day_labels + hours / 24.0,
            attrs={"units": "day as %Y%m%d.%f", "calendar": "proleptic_gregorian"},
        )
    else:
        time_coordinate = time
    return xr.Dataset(
        {
            u_name: (("time", "height", "lat", "lon"), u),
            v_name: (("time", "height", "lat", "lon"), v),
        },
        coords={"time": time_coordinate, "height": [10.0], "lat": lat, "lon": lon},
    )


def create_synthetic_data(root: Path, *, missing: bool = False, big_outside: bool = False) -> None:
    root.mkdir(parents=True, exist_ok=True)
    low_lat = np.array([3.0, 2.0, 1.0, 0.0], dtype=np.float32)
    low_lon = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float32)
    high_lat = np.array([3.25, 3.0, 2.5, 2.0, 1.5, 1.0, 0.5, 0.0, -0.25], dtype=np.float32)
    high_lon = np.arange(-0.25, 3.26, 0.25, dtype=np.float32)

    combined_times = [
        "2022-12-31T20:00:00",
        "2022-12-31T21:00:00",
        "2022-12-31T22:00:00",
        "2022-12-31T23:00:00",
    ]
    year_2023_times = [
        "2023-01-01T00:00:00",
        "2023-01-01T01:00:00",
        "2023-01-01T02:00:00",
        "2023-01-01T03:00:00",
    ]
    year_2024_times = ["2024-01-01T00:00:00", "2024-01-01T01:00:00", "2024-01-01T02:00:00"]
    _dataset(combined_times, low_lat, low_lon).to_netcdf(
        root / "uv10_2019_2022_clipped_LRes.nc", engine="netcdf4"
    )
    _dataset(year_2023_times, low_lat, low_lon).to_netcdf(
        root / "uv10_2023_clipped_LRes.nc", engine="netcdf4"
    )
    _dataset(year_2024_times, low_lat, low_lon).to_netcdf(
        root / "uv10_2024_clipped_LRes.nc", engine="netcdf4"
    )

    train_target = _dataset(
        combined_times[-2:],
        high_lat,
        high_lon,
        "u_10m",
        "v_10m",
        u_base=5.0,
        v_base=3.0,
        numeric_time=True,
    )
    train_target.to_netcdf(root / "uv10_2022_clipped_HR.nc", engine="netcdf4")
    val_target = _dataset(
        year_2023_times,
        high_lat,
        high_lon,
        "u_10m",
        "v_10m",
        u_base=100.0 if big_outside else 5.0,
        v_base=-100.0 if big_outside else 3.0,
        numeric_time=True,
    )
    val_target.to_netcdf(root / "uv10_2023_clipped_HR.nc", engine="netcdf4")
    test_target = _dataset(
        ["2024-01-01T02:00:00", "2024-10-31T00:00:00"],
        high_lat,
        high_lon,
        "u_10m",
        "v_10m",
        u_base=5.0,
        v_base=3.0,
        numeric_time=True,
    )
    if missing:
        test_target["u_10m"].values[0, 0, 2, 2] = np.nan
    test_target.to_netcdf(root / "uv10_2024_clipped_HR.nc", engine="netcdf4")

    elevation = np.broadcast_to(
        np.linspace(0.0, 100.0, len(high_lon))[None, :], (len(high_lat), len(high_lon))
    )
    mask = np.zeros((len(high_lat), len(high_lon)), dtype=np.float32)
    mask[:, len(high_lon) // 2 :] = 1.0
    xr.Dataset(
        {
            "elevation": (("lat", "lon"), elevation.astype(np.float32)),
            "land_sea_mask": (("lat", "lon"), mask),
        },
        # Static data may store the same grid in a different latitude order.
        coords={"lat": high_lat[::-1], "lon": high_lon},
    ).to_netcdf(root / "fj_HR.nc", engine="netcdf4")


@pytest.fixture
def synthetic_root(tmp_path: Path) -> Path:
    root = tmp_path / "data"
    create_synthetic_data(root)
    return root


@pytest.fixture
def project_config(tmp_path: Path, synthetic_root: Path) -> ProjectConfig:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""
data:
  root: ${{UVDOWNSCALER_DATA_ROOT}}
  static_file: fj_HR.nc
  static_feature_set: terrain-mask-v1
  batch_size: 2
  num_workers: 0
  persistent_workers: false
split:
  train_years: [2022]
  val_years: [2023]
  test_years: [2024]
model:
  base_channels: 4
  depth: 2
training:
  accelerator: cpu
  devices: 1
  precision: 32-true
  log_dir: {tmp_path / "logs"}
  checkpoint_dir: {tmp_path / "checkpoints"}
  deterministic_checkpoint: {tmp_path / "checkpoints" / "deterministic.ckpt"}
  diffusion_checkpoint: {tmp_path / "checkpoints" / "diffusion.ckpt"}
diffusion:
  sampler_steps: 3
  ensemble_members: 3
  max_epochs: 1
  sigma_min: 0.01
  sigma_max: 2.0
""",
        encoding="utf-8",
    )
    return load_config(config_path, environ={"UVDOWNSCALER_DATA_ROOT": str(synthetic_root)})


@pytest.fixture
def override_config(project_config: ProjectConfig):
    def apply(**sections: dict[str, Any]) -> ProjectConfig:
        for section, values in sections.items():
            instance = getattr(project_config, section)
            for key, value in values.items():
                setattr(instance, key, value)
        return project_config

    return apply
