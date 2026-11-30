"""Online NetCDF catalog, sample construction, and training statistics."""

from __future__ import annotations

import atexit
import calendar
import contextlib
import gc
import math
import os
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import xarray as xr
from numpy.typing import NDArray
from torch.utils.data import DataLoader, Dataset

from uvdownscaler.config import ProjectConfig
from uvdownscaler.errors import DataValidationError, MissingDataError
from uvdownscaler.interpolation import conservative_bilinear_interpolate

GRID_CONVENTION = {
    "latitude_order": "source order preserved; interpolation sorts ascending",
    "time_order": "chronological",
    "units": {"longitude": "degrees_east", "latitude": "degrees_north"},
}

TIME_FEATURE_VERSION = "periodic-sin-cos-v1"
TIME_FEATURE_ORDER = [
    "sin_time_of_day",
    "cos_time_of_day",
    "sin_day_position",
    "cos_day_position",
]

# Static coordinates can differ from HR coordinates by a few float32 ULPs after
# source processing. This tolerance is far smaller than the actual grid spacing.
_STATIC_COORDINATE_TOLERANCE_DEGREES = 1.0e-5


@dataclass(frozen=True, slots=True)
class WindStatistics:
    """Physical-unit target wind statistics computed from training targets only."""

    u_mean: float
    u_std: float
    v_mean: float
    v_std: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class TerrainStatistics:
    """Statistics of signed-log terrain over the complete target grid."""

    mean: float
    std: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class TrainingStatistics:
    """All normalization constants, serialized into stage-one checkpoints."""

    wind: WindStatistics
    terrain: TerrainStatistics

    def to_dict(self) -> dict[str, Any]:
        return {"wind": self.wind.to_dict(), "terrain": self.terrain.to_dict()}

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> TrainingStatistics:
        try:
            result = cls(
                wind=WindStatistics(**value["wind"]),
                terrain=TerrainStatistics(**value["terrain"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise DataValidationError(f"Invalid training statistics: {exc}") from exc
        values = [
            result.wind.u_mean,
            result.wind.u_std,
            result.wind.v_mean,
            result.wind.v_std,
            result.terrain.mean,
            result.terrain.std,
        ]
        if not all(math.isfinite(item) for item in values):
            raise DataValidationError("Training statistics must all be finite.")
        if min(result.wind.u_std, result.wind.v_std, result.terrain.std) <= 0:
            raise DataValidationError("Training statistics standard deviations must be positive.")
        return result


@dataclass(frozen=True, slots=True)
class ResidualStatistics:
    """Centering and scale of truth minus deterministic prediction."""

    u_mean: float
    v_mean: float
    sigma_data: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> ResidualStatistics:
        try:
            result = cls(**value)
        except (TypeError, ValueError) as exc:
            raise DataValidationError(f"Invalid residual statistics: {exc}") from exc
        if result.sigma_data <= 0 or not all(
            math.isfinite(item) for item in (result.u_mean, result.v_mean, result.sigma_data)
        ):
            raise DataValidationError("Residual statistics must be finite with sigma_data > 0.")
        return result


@dataclass(frozen=True, slots=True)
class CatalogReport:
    """Serializable data inspection report."""

    low_res_grid: dict[str, Any]
    high_res_grid: dict[str, Any]
    static_grid: dict[str, Any]
    split_samples: dict[str, int]
    split_time_ranges: dict[str, dict[str, str | None]]
    target_times: dict[str, int]
    missing: dict[str, int]
    files: dict[str, list[str]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class _WorkerFiles:
    """Per-process lazy NetCDF handles. Forked workers never share file objects."""

    def __init__(self) -> None:
        self.pid = os.getpid()
        self.datasets: dict[Path, xr.Dataset] = {}
        atexit.register(self.close)

    def get(self, path: Path) -> xr.Dataset:
        if self.pid != os.getpid():
            self.close()
            self.pid = os.getpid()
        if path not in self.datasets:
            try:
                self.datasets[path] = xr.open_dataset(path, engine="netcdf4", decode_times=True)
            except Exception as exc:
                raise DataValidationError(f"Cannot open NetCDF file {path}: {exc}") from exc
        return self.datasets[path]

    def close(self) -> None:
        for dataset in self.datasets.values():
            with contextlib.suppress(Exception):
                dataset.close()
        self.datasets.clear()


def _datetime64(value: Any) -> np.datetime64:
    return np.datetime64(value, "s")


def _iso(value: np.datetime64 | datetime | None) -> str | None:
    if value is None:
        return None
    return str(_datetime64(value))


def periodic_time_features(timestamp: np.datetime64 | datetime) -> NDArray[np.float32]:
    """Encode a timezone-naive target time as the four fixed periodic features."""

    value = np.datetime64(timestamp, "us")
    if np.isnat(value):
        raise ValueError("Target timestamp cannot be NaT.")
    day = value.astype("datetime64[D]")
    date = day.astype(datetime)
    seconds_since_midnight = (
        float((value - day.astype("datetime64[us]")).astype("timedelta64[us]").astype(np.int64))
        / 1_000_000.0
    )
    hours_since_midnight = seconds_since_midnight / 3600.0
    days_in_year = 366 if calendar.isleap(date.year) else 365
    day_position = (date.timetuple().tm_yday - 1 + hours_since_midnight / 24.0) / days_in_year
    time_of_day_angle = 2.0 * math.pi * hours_since_midnight / 24.0
    day_position_angle = 2.0 * math.pi * day_position
    return np.asarray(
        [
            math.sin(time_of_day_angle),
            math.cos(time_of_day_angle),
            math.sin(day_position_angle),
            math.cos(day_position_angle),
        ],
        dtype=np.float32,
    )


def _static_coordinate_indices(
    source_coordinates: NDArray[np.float32],
    target_coordinates: NDArray[np.float32],
    *,
    coordinate_name: str,
    static_path: Path,
) -> NDArray[np.intp]:
    """Map each target coordinate to exactly one tolerated static coordinate."""

    if source_coordinates.size != target_coordinates.size:
        raise DataValidationError(
            f"Static {coordinate_name} coordinates in {static_path} have length "
            f"{source_coordinates.size}, expected {target_coordinates.size}."
        )
    matches = np.isclose(
        source_coordinates[:, None],
        target_coordinates[None, :],
        rtol=0.0,
        atol=_STATIC_COORDINATE_TOLERANCE_DEGREES,
        equal_nan=False,
    )
    if np.any(matches.sum(axis=0) != 1) or np.any(matches.sum(axis=1) != 1):
        raise DataValidationError(
            f"Static {coordinate_name} coordinates in {static_path} cannot be aligned "
            "one-to-one with target coordinates within tolerance "
            f"{_STATIC_COORDINATE_TOLERANCE_DEGREES:g} degrees."
        )
    return np.argmax(matches, axis=0).astype(np.intp)


class NetCDFCatalog:
    """Validated, lazily opened source-file catalog and split index."""

    def __init__(self, config: ProjectConfig) -> None:
        self.config = config
        self.root = Path(config.data.root).expanduser().resolve()
        if not self.root.is_dir():
            raise DataValidationError(
                f"UVDOWNSCALER_DATA_ROOT does not point to a readable directory: {self.root}"
            )
        self.high_files = self._discover_high_files()
        self.low_files = self._discover_low_files()
        self.static_file = self._required_file(config.data.static_file)

        self.low_lat, self.low_lon = self._read_grid(
            self.low_files[0], config.data.low_res_variables
        )
        self.high_lat, self.high_lon = self._read_grid(
            self.high_files[0], config.data.high_res_variables
        )
        self.static_lat, self.static_lon = self._read_grid(
            self.static_file, ("elevation", "land_sea_mask")
        )
        self._validate_all_files()
        self.low_time_locations = self._collect_times(self.low_files)
        self.high_time_locations = self._collect_times(self.high_files)
        self.split_times: dict[str, list[np.datetime64]] = {}
        self.split_dropped: dict[str, int] = {}
        self._build_split_index()

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.high_lat), len(self.high_lon))

    def _required_file(self, filename: str) -> Path:
        path = self.root / filename
        if not path.is_file():
            raise DataValidationError(f"Required data file is missing: {path}")
        return path

    def _discover_high_files(self) -> list[Path]:
        years = sorted(
            set(self.config.split.train_years)
            | set(self.config.split.val_years)
            | set(self.config.split.test_years)
        )
        paths: list[Path] = []
        for year in years:
            path = self.root / self.config.data.high_res_template.format(year=year)
            if not path.is_file():
                raise DataValidationError(
                    f"High-resolution target file for {year} is missing: {path}"
                )
            paths.append(path)
        return paths

    def _discover_low_files(self) -> list[Path]:
        all_years = sorted(
            set(self.config.split.train_years)
            | set(self.config.split.val_years)
            | set(self.config.split.test_years)
        )
        paths: list[Path] = []
        combined = self.root / self.config.data.combined_low_res
        if combined.is_file():
            paths.append(combined)
        for year in all_years:
            candidate = self.root / self.config.data.low_res_template.format(year=year)
            if candidate.is_file() and candidate not in paths:
                paths.append(candidate)
        if not paths:
            raise DataValidationError(
                f'No low-resolution files were found under {self.root} using "'
                f'{self.config.data.low_res_template}" or "{self.config.data.combined_low_res}".'
            )
        return paths

    def _check_variables(self, path: Path, variables: tuple[str, str]) -> None:
        try:
            with xr.open_dataset(path, engine="netcdf4", decode_times=True) as dataset:
                missing = [name for name in variables if name not in dataset.variables]
                if missing:
                    raise DataValidationError(
                        f"{path} is missing required variables {missing}; found {list(dataset.variables)}"
                    )
                for name in variables:
                    dims = dataset[name].dims
                    if "lat" not in dims or "lon" not in dims:
                        raise DataValidationError(
                            f"{path}:{name} must contain lat/lon dimensions, found {dims}."
                        )
                    if "time" not in dims:
                        raise DataValidationError(f"{path}:{name} must contain a time dimension.")
                if "time" not in dataset.coords:
                    raise DataValidationError(f"{path} has no time coordinate.")
        except DataValidationError:
            raise
        except Exception as exc:
            raise DataValidationError(f"Cannot inspect NetCDF file {path}: {exc}") from exc

    def _read_grid(
        self, path: Path, variables: tuple[str, str]
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        try:
            with xr.open_dataset(path, engine="netcdf4", decode_times=True) as dataset:
                missing = [name for name in variables if name not in dataset.variables]
                if missing or "lat" not in dataset.coords or "lon" not in dataset.coords:
                    raise DataValidationError(
                        f"{path} lacks variables/coordinates needed for the grid."
                    )
                lat = np.asarray(dataset.lat.values, dtype=np.float64)
                lon = np.asarray(dataset.lon.values, dtype=np.float64)
        except DataValidationError:
            raise
        except Exception as exc:
            raise DataValidationError(f"Cannot read coordinates from {path}: {exc}") from exc
        if lat.ndim != 1 or lon.ndim != 1 or not np.all(np.isfinite(lat)):
            raise DataValidationError(f"{path} has invalid latitude/longitude coordinates.")
        if (
            not np.all(np.isfinite(lon))
            or np.unique(lat).size != lat.size
            or np.unique(lon).size != lon.size
        ):
            raise DataValidationError(f"{path} has non-unique or non-finite coordinates.")
        return lat.astype(np.float32), lon.astype(np.float32)

    def _validate_all_files(self) -> None:
        expected_low = (len(self.low_lat), len(self.low_lon))
        expected_high = self.shape
        for path in self.low_files:
            self._check_variables(path, self.config.data.low_res_variables)
            self._check_field_shape(path, self.config.data.low_res_variables, expected_low)
            self._check_grid_matches(path, self.low_lat, self.low_lon)
        for path in self.high_files:
            self._check_variables(path, self.config.data.high_res_variables)
            self._check_field_shape(path, self.config.data.high_res_variables, expected_high)
            self._check_grid_matches(path, self.high_lat, self.high_lon)
        try:
            with xr.open_dataset(self.static_file, engine="netcdf4") as dataset:
                for name in ("elevation", "land_sea_mask"):
                    if name not in dataset.variables:
                        raise DataValidationError(
                            f"{self.static_file} is missing static variable {name}."
                        )
                    field = dataset[name]
                    if tuple(field.sizes.get(dim, -1) for dim in ("lat", "lon")) != expected_high:
                        raise DataValidationError(
                            f"{self.static_file}:{name} shape {field.shape} does not match {expected_high}."
                        )
                    values = np.asarray(field.load().values)
                    if not np.all(np.isfinite(values)):
                        raise MissingDataError(
                            f"{self.static_file}:{name} contains non-finite values."
                        )
                mask_values = np.asarray(dataset["land_sea_mask"].values)
                if not np.all(np.isin(mask_values, (0.0, 1.0))):
                    raise DataValidationError(
                        "land_sea_mask must contain only binary values 0 and 1."
                    )
                _static_coordinate_indices(
                    self.static_lat,
                    self.high_lat,
                    coordinate_name="lat",
                    static_path=self.static_file,
                )
                _static_coordinate_indices(
                    self.static_lon,
                    self.high_lon,
                    coordinate_name="lon",
                    static_path=self.static_file,
                )
        except DataValidationError:
            raise
        except Exception as exc:
            raise DataValidationError(
                f"Cannot inspect static file {self.static_file}: {exc}"
            ) from exc

    def _check_field_shape(
        self, path: Path, variables: tuple[str, str], expected: tuple[int, int]
    ) -> None:
        with xr.open_dataset(path, engine="netcdf4", decode_times=True) as dataset:
            for name in variables:
                field = dataset[name]
                shape = (
                    field.sizes.get("lat", -1),
                    field.sizes.get("lon", -1),
                )
                if shape != expected:
                    raise DataValidationError(
                        f"{path}:{name} horizontal shape {shape} does not match {expected}."
                    )
                if "height" in field.dims and field.sizes["height"] != 1:
                    raise DataValidationError(
                        f"{path}:{name} must have a singleton height dimension, found {field.shape}."
                    )

    def _check_grid_matches(
        self, path: Path, expected_lat: NDArray[np.float32], expected_lon: NDArray[np.float32]
    ) -> None:
        with xr.open_dataset(path, engine="netcdf4", decode_times=True) as dataset:
            if not np.allclose(
                dataset.lat.values, expected_lat, equal_nan=False
            ) or not np.allclose(dataset.lon.values, expected_lon, equal_nan=False):
                raise DataValidationError(f"Coordinates in {path} are inconsistent across files.")

    def _normalize_time_coordinate(self, dataset: xr.Dataset, path: Path) -> NDArray[np.datetime64]:
        raw = np.asarray(dataset.time.values)
        if raw.ndim != 1 or raw.size == 0:
            raise DataValidationError(f"{path} has an empty or non-vector time coordinate.")
        if np.issubdtype(raw.dtype, np.datetime64):
            # Sub-hour precision is part of the required target-time encoding.
            return raw.astype("datetime64[s]")
        if np.issubdtype(raw.dtype, np.number):
            units = str(dataset.time.attrs.get("units", ""))
            if units != "day as %Y%m%d.%f":
                raise DataValidationError(
                    f"{path} uses unsupported numeric time units {units!r}; expected "
                    "a datetime64 coordinate or 'day as %Y%m%d.%f'."
                )
            numeric = raw.astype(np.float64)
            if not np.all(np.isfinite(numeric)):
                raise DataValidationError(f"{path} time coordinate contains non-finite values.")
            day_numbers = np.floor(numeric).astype(np.int64)
            if np.any((day_numbers < 10000101) | (day_numbers > 99991231)):
                raise DataValidationError(f"{path} contains invalid YYYYMMDD time values.")
            date_strings = [
                f"{value // 10000:04d}-{(value // 100) % 100:02d}-{value % 100:02d}"
                for value in day_numbers
            ]
            dates = np.asarray(date_strings).astype("datetime64[D]")
            second_offsets = np.rint((numeric - day_numbers) * 86_400.0).astype("timedelta64[s]")
            return dates + second_offsets
        raise DataValidationError(
            f"{path} time coordinate dtype {raw.dtype} is unsupported; "
            "expected datetime64 or 'day as %Y%m%d.%f' numeric time."
        )

    def _collect_times(self, paths: list[Path]) -> dict[np.datetime64, tuple[Path, int]]:
        locations: dict[np.datetime64, tuple[Path, int]] = {}
        for path in paths:
            with xr.open_dataset(path, engine="netcdf4", decode_times=True) as dataset:
                normalized = self._normalize_time_coordinate(dataset, path)
            for time_index, timestamp in enumerate(normalized):
                key = _datetime64(timestamp)
                if np.isnat(key):
                    raise DataValidationError(f"{path} contains an invalid (NaT) timestamp.")
                if key in locations:
                    raise DataValidationError(
                        f"Duplicate timestamp {key} occurs in {locations[key][0]} and {path}; "
                        "source time coverage must be unique."
                    )
                locations[key] = (path, time_index)
        return dict(sorted(locations.items()))

    def _build_split_index(self) -> None:
        for split_name, years in (
            ("train", self.config.split.train_years),
            ("val", self.config.split.val_years),
            ("test", self.config.split.test_years),
        ):
            target_times = [
                timestamp
                for timestamp in self.high_time_locations
                if int(str(timestamp)[:4]) in years
            ]
            valid: list[np.datetime64] = []
            for timestamp in target_times:
                required = [
                    timestamp - np.timedelta64(offset, "h")
                    for offset in range(self.config.data.history_hours, -1, -1)
                ]
                if all(item in self.low_time_locations for item in required):
                    valid.append(timestamp)
            self.split_times[split_name] = valid
            self.split_dropped[split_name] = len(target_times) - len(valid)

    def times_for_split(self, split: str) -> list[np.datetime64]:
        if split not in self.split_times:
            raise ValueError(f"Unknown split {split!r}; choose train, val, or test.")
        return list(self.split_times[split])

    def _slice_field(
        self,
        files: _WorkerFiles,
        path: Path,
        variable: str,
        time_index: int | None,
    ) -> NDArray[np.float32]:
        dataset = files.get(path)
        try:
            field = dataset[variable]
            if time_index is not None:
                field = field.isel(time=time_index)
            if "height" in field.dims:
                field = field.isel(height=0)
            loaded = field.transpose("lat", "lon").load()
            values = np.asarray(loaded.values, dtype=np.float32)
            expected_shape = (dataset.sizes["lat"], dataset.sizes["lon"])
        except Exception as exc:
            raise DataValidationError(
                f"Cannot read {variable} at time index {time_index} from {path}: {exc}"
            ) from exc
        if values.shape != expected_shape:
            raise DataValidationError(
                f"Read {variable} from {path} with shape {values.shape}, expected {expected_shape}."
            )
        if not np.all(np.isfinite(values)):
            count = int(np.size(values) - np.isfinite(values).sum())
            raise MissingDataError(
                f"{path}:{variable} at time index {time_index} contains {count} non-finite values."
            )
        return values

    def load_sample_arrays(
        self, timestamp: np.datetime64, files: _WorkerFiles
    ) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
        """Load one sample and return low history, target, elevation, and mask.

        Shapes are (T, variable, lat, lon), (variable, lat, lon), (lat, lon), (lat, lon).
        """

        history_times = [
            timestamp - np.timedelta64(offset, "h")
            for offset in range(self.config.data.history_hours, -1, -1)
        ]
        history: list[NDArray[np.float32]] = []
        for history_time in history_times:
            low_location = self.low_time_locations.get(history_time)
            if low_location is None:
                raise MissingDataError(f"No low-resolution source time for {history_time}.")
            low_path, low_index = low_location
            components = []
            for variable in self.config.data.low_res_variables:
                raw = self._slice_field(files, low_path, variable, low_index)
                components.append(
                    conservative_bilinear_interpolate(
                        raw, self.low_lat, self.low_lon, self.high_lat, self.high_lon
                    )
                )
                if components[-1].shape != self.shape:
                    raise DataValidationError(
                        f"Interpolated {variable} has shape {components[-1].shape}, expected {self.shape}."
                    )
            history.append(np.stack(components, axis=0))

        high_location = self.high_time_locations.get(timestamp)
        if high_location is None:
            raise MissingDataError(f"No high-resolution target time for {timestamp}.")
        high_path, high_index = high_location
        target = np.stack(
            [
                self._slice_field(files, high_path, variable, high_index)
                for variable in self.config.data.high_res_variables
            ],
            axis=0,
        )
        elevation = self._load_static_field(files, "elevation")
        mask = self._load_static_field(files, "land_sea_mask")
        if not np.all(np.isin(mask, (0.0, 1.0))):
            raise DataValidationError("land_sea_mask must contain only binary values 0 and 1.")
        return np.stack(history, axis=0), target, elevation, mask

    def _load_static_field(self, files: _WorkerFiles, variable: str) -> NDArray[np.float32]:
        dataset = files.get(self.static_file)
        lat_indices = _static_coordinate_indices(
            self.static_lat,
            self.high_lat,
            coordinate_name="lat",
            static_path=self.static_file,
        )
        lon_indices = _static_coordinate_indices(
            self.static_lon,
            self.high_lon,
            coordinate_name="lon",
            static_path=self.static_file,
        )
        try:
            loaded = dataset[variable].transpose("lat", "lon").load()
            values = np.asarray(loaded.values, dtype=np.float32)
        except Exception as exc:
            raise DataValidationError(
                f"Cannot align static field {variable} from {self.static_file}: {exc}"
            ) from exc
        values = values[np.ix_(lat_indices, lon_indices)]
        if values.shape != self.shape:
            raise DataValidationError(
                f"Aligned static field {variable} has shape {values.shape}, expected {self.shape}."
            )
        if not np.all(np.isfinite(values)):
            raise MissingDataError(f"{self.static_file}:{variable} contains non-finite values.")
        return values

    def count_missing(self) -> dict[str, int]:
        """Count non-finite cells by source group without loading a complete variable at once."""

        counts = {"low_res": 0, "high_res": 0, "static": 0}
        chunk = self.config.data.stats_chunk_times
        for path, variables, key in (
            *[(path, self.config.data.low_res_variables, "low_res") for path in self.low_files],
            *[(path, self.config.data.high_res_variables, "high_res") for path in self.high_files],
        ):
            with xr.open_dataset(path, engine="netcdf4", decode_times=True) as dataset:
                time_count = dataset.sizes["time"]
                for variable in variables:
                    for start in range(0, time_count, chunk):
                        values = (
                            dataset[variable].isel(time=slice(start, start + chunk)).load().values
                        )
                        counts[key] += int(np.size(values) - np.isfinite(values).sum())
        with xr.open_dataset(self.static_file, engine="netcdf4") as dataset:
            for variable in ("elevation", "land_sea_mask"):
                values = dataset[variable].load().values
                counts["static"] += int(np.size(values) - np.isfinite(values).sum())
        return counts

    def report(self, include_missing: bool = True) -> CatalogReport:
        """Create a complete inspection report while preserving source coordinate order."""

        ranges: dict[str, dict[str, str | None]] = {}
        for split, times in self.split_times.items():
            ranges[split] = {
                "start": _iso(times[0]) if times else None,
                "end": _iso(times[-1]) if times else None,
            }
        missing = (
            self.count_missing()
            if include_missing
            else {"low_res": -1, "high_res": -1, "static": -1}
        )
        return CatalogReport(
            low_res_grid={"lat": self.low_lat.tolist(), "lon": self.low_lon.tolist()},
            high_res_grid={"lat": self.high_lat.tolist(), "lon": self.high_lon.tolist()},
            static_grid={"shape": list(self.shape), "mask_values": [0, 1]},
            split_samples={key: len(value) for key, value in self.split_times.items()},
            split_time_ranges=ranges,
            target_times={
                key: sum(int(str(item)[:4]) in years for item in self.high_time_locations)
                for key, years in (
                    ("train", self.config.split.train_years),
                    ("val", self.config.split.val_years),
                    ("test", self.config.split.test_years),
                )
            },
            missing={**missing, "dropped_incomplete": sum(self.split_dropped.values())},
            files={
                "low_res": [path.name for path in self.low_files],
                "high_res": [path.name for path in self.high_files],
                "static": [self.static_file.name],
            },
        )


class UVDownscalerDataset(Dataset[dict[str, torch.Tensor]]):
    """Random-access dataset with worker-local lazy NetCDF handles."""

    def __init__(
        self,
        catalog: NetCDFCatalog,
        split: str,
        statistics: TrainingStatistics | None = None,
    ) -> None:
        self.catalog = catalog
        self.split = split
        self.times = catalog.times_for_split(split)
        if not self.times:
            raise DataValidationError(
                f"Split {split!r} has no complete target samples. Run inspect-data for missing history."
            )
        self.statistics = statistics
        self._files: _WorkerFiles | None = None

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_files"] = None
        return state

    def __del__(self) -> None:
        files = getattr(self, "_files", None)
        if files is not None:
            files.close()

    def __len__(self) -> int:
        return len(self.times)

    def _worker_files(self) -> _WorkerFiles:
        pid = os.getpid()
        if self._files is None or self._files.pid != pid:
            if self._files is not None:
                self._files.close()
            self._files = _WorkerFiles()
        return self._files

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        target_time = self.times[index]
        history, target, elevation, mask = self.catalog.load_sample_arrays(
            target_time, self._worker_files()
        )
        log_elevation = np.sign(elevation) * np.log1p(np.abs(elevation))
        if self.statistics is None:
            wind_for_model = history.transpose(0, 1, 2, 3).copy()
            terrain_for_model = log_elevation
            target_for_model = target
        else:
            means = np.array(
                [self.statistics.wind.u_mean, self.statistics.wind.v_mean],
                dtype=np.float32,
            )[None, :, None, None]
            stds = np.array(
                [self.statistics.wind.u_std, self.statistics.wind.v_std],
                dtype=np.float32,
            )[None, :, None, None]
            wind_for_model = (history - means) / stds
            target_for_model = (target - means[0]) / stds[0]
            terrain_for_model = (
                log_elevation - self.statistics.terrain.mean
            ) / self.statistics.terrain.std

        return {
            "wind": torch.from_numpy(np.ascontiguousarray(wind_for_model, dtype=np.float32)),
            "terrain": torch.from_numpy(
                np.ascontiguousarray(terrain_for_model[None, :, :], dtype=np.float32)
            ),
            "mask": torch.from_numpy(np.ascontiguousarray(mask[None, :, :], dtype=np.float32)),
            "target": torch.from_numpy(np.ascontiguousarray(target_for_model, dtype=np.float32)),
            "baseline": torch.from_numpy(
                np.ascontiguousarray(wind_for_model[-1].copy(), dtype=np.float32)
            ),
            "raw_target": torch.from_numpy(np.ascontiguousarray(target, dtype=np.float32)),
            "raw_baseline": torch.from_numpy(
                np.ascontiguousarray(history[-1].copy(), dtype=np.float32)
            ),
            "time_features": torch.from_numpy(periodic_time_features(target_time)),
        }

    def __repr__(self) -> str:
        return f"UVDownscalerDataset(split={self.split!r}, samples={len(self)}, shape={self.catalog.shape})"


def compute_training_statistics(catalog: NetCDFCatalog) -> TrainingStatistics:
    """Stream target-year high-resolution fields to obtain train-only normalization."""

    config = catalog.config
    sum_u = sum_v = sum_u2 = sum_v2 = 0.0
    count = 0
    train_years = set(config.split.train_years)
    for path in catalog.high_files:
        with xr.open_dataset(path, engine="netcdf4", decode_times=True) as dataset:
            time_years = np.asarray(
                [int(str(item)[:4]) for item in dataset.time.values], dtype=np.int64
            )
            train_indices = np.flatnonzero(np.isin(time_years, list(train_years)))
            if train_indices.size == 0:
                continue
            for start in range(0, train_indices.size, config.data.stats_chunk_times):
                time_indices = train_indices[start : start + config.data.stats_chunk_times]
                u = np.asarray(
                    dataset[config.data.high_res_variables[0]].isel(time=time_indices).load().values
                )
                v = np.asarray(
                    dataset[config.data.high_res_variables[1]].isel(time=time_indices).load().values
                )
                if not np.all(np.isfinite(u)) or not np.all(np.isfinite(v)):
                    raise MissingDataError(f"Non-finite target wind in {path} prevents statistics.")
                sum_u += float(u.sum(dtype=np.float64))
                sum_v += float(v.sum(dtype=np.float64))
                sum_u2 += float(np.square(u, dtype=np.float64).sum())
                sum_v2 += float(np.square(v, dtype=np.float64).sum())
                count += u.size
    if count == 0:
        raise DataValidationError("No target samples belong to the configured training years.")
    mean_u = sum_u / count
    mean_v = sum_v / count
    std_u = math.sqrt(max(sum_u2 / count - mean_u**2, 0.0))
    std_v = math.sqrt(max(sum_v2 / count - mean_v**2, 0.0))
    if min(std_u, std_v) <= np.finfo(np.float32).eps:
        raise DataValidationError("Training wind standard deviation is numerically zero.")

    with xr.open_dataset(catalog.static_file, engine="netcdf4") as dataset:
        elevation = np.asarray(dataset["elevation"].load().values, dtype=np.float64)
    if not np.all(np.isfinite(elevation)):
        raise MissingDataError(
            "Elevation contains non-finite values; terrain statistics are invalid."
        )
    transformed = np.sign(elevation) * np.log1p(np.abs(elevation))
    terrain_std = float(transformed.std())
    if terrain_std <= np.finfo(np.float32).eps:
        raise DataValidationError("Transformed terrain standard deviation is numerically zero.")
    return TrainingStatistics(
        wind=WindStatistics(mean_u, std_u, mean_v, std_v),
        terrain=TerrainStatistics(float(transformed.mean()), terrain_std),
    )


def make_dataloader(
    dataset: UVDownscalerDataset,
    config: ProjectConfig,
    *,
    shuffle: bool,
    batch_size: int | None = None,
) -> DataLoader[dict[str, torch.Tensor]]:
    """Build a deterministic random-access DataLoader with worker-local file handles."""

    generator = torch.Generator()
    generator.manual_seed(config.training.seed)
    return DataLoader(
        dataset,
        batch_size=config.data.batch_size if batch_size is None else batch_size,
        shuffle=shuffle,
        num_workers=config.data.num_workers,
        pin_memory=config.data.pin_memory,
        persistent_workers=config.data.persistent_workers if config.data.num_workers > 0 else False,
        generator=generator,
    )


def close_worker_files(dataset: UVDownscalerDataset) -> None:
    """Explicitly close handles, mainly for worker shutdown hooks and tests."""

    if dataset._files is not None:
        dataset._files.close()
        dataset._files = None
    gc.collect()


def data_contract(config: ProjectConfig) -> dict[str, Any]:
    """Serialize the data contract that checkpoints must match."""

    return {
        "low_res_variables": list(config.data.low_res_variables),
        "high_res_variables": list(config.data.high_res_variables),
        "history_hours": config.data.history_hours,
        "model_channels": CHANNEL_ORDER,
        "grid_convention": GRID_CONVENTION,
        "time_feature_version": TIME_FEATURE_VERSION,
        "time_feature_order": list(TIME_FEATURE_ORDER),
    }


CHANNEL_ORDER = [
    "u_t-2",
    "v_t-2",
    "u_t-1",
    "v_t-1",
    "u_t",
    "v_t",
    "terrain_signed_log1p_normalized",
    "land_sea_mask",
]
