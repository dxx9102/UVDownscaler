"""Online NetCDF catalog, sample construction, and training statistics."""

from __future__ import annotations

import atexit
import calendar
import contextlib
import gc
import hashlib
import json
import logging
import math
import os
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterable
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
NORMALIZATION_VERSION = "input-lowres-v1-land-terrain-v1"
STATIC_FEATURE_SETS = ("terrain-mask-v1", "terrain-mask-coast-distance-v1")
COAST_DISTANCE_VARIABLE = "distance_to_coast"
STATISTICS_SCHEMA_VERSION = 1

# Static coordinates can differ from HR coordinates by a few float32 ULPs after
# source processing. This tolerance is far smaller than the actual grid spacing.
_STATIC_COORDINATE_TOLERANCE_DEGREES = 1.0e-5
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class WindStatistics:
    """Physical-unit wind statistics for input or target fields."""

    u_mean: float
    u_std: float
    v_mean: float
    v_std: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class TerrainStatistics:
    """Land-only statistics of signed-log terrain."""

    mean: float
    std: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class CoastDistanceStatistics:
    """Sea-only statistics of log1p distance to the ocean coastline (km)."""

    mean: float
    std: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class TrainingStatistics:
    """All normalization constants, serialized into stage-one checkpoints."""

    input_wind: WindStatistics
    target_wind: WindStatistics
    terrain: TerrainStatistics
    coast_distance: CoastDistanceStatistics | None = None

    def to_dict(self) -> dict[str, Any]:
        result = {
            "input_wind": self.input_wind.to_dict(),
            "target_wind": self.target_wind.to_dict(),
            "terrain": self.terrain.to_dict(),
            "coast_distance": (
                self.coast_distance.to_dict() if self.coast_distance is not None else None
            ),
        }
        return result

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> TrainingStatistics:
        try:
            result = cls(
                input_wind=WindStatistics(**value["input_wind"]),
                target_wind=WindStatistics(**value["target_wind"]),
                terrain=TerrainStatistics(**value["terrain"]),
                coast_distance=(
                    CoastDistanceStatistics(**value["coast_distance"])
                    if value.get("coast_distance") is not None
                    else None
                ),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise DataValidationError(f"Invalid training statistics: {exc}") from exc
        values = [
            result.input_wind.u_mean,
            result.input_wind.u_std,
            result.input_wind.v_mean,
            result.input_wind.v_std,
            result.target_wind.u_mean,
            result.target_wind.u_std,
            result.target_wind.v_mean,
            result.target_wind.v_std,
            result.terrain.mean,
            result.terrain.std,
        ]
        if result.coast_distance is not None:
            values.extend([result.coast_distance.mean, result.coast_distance.std])
        if not all(math.isfinite(item) for item in values):
            raise DataValidationError("Training statistics must all be finite.")
        if (
            min(
                result.input_wind.u_std,
                result.input_wind.v_std,
                result.target_wind.u_std,
                result.target_wind.v_std,
                result.terrain.std,
                result.coast_distance.std if result.coast_distance is not None else float("inf"),
            )
            <= 0
        ):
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
    """Per-process lazy NetCDF handles and decoded training caches."""

    def __init__(self) -> None:
        self.pid = os.getpid()
        self.datasets: dict[Path, xr.Dataset] = {}
        self.low_res_series: dict[tuple[Path, str], NDArray[np.float32]] = {}
        self.static_fields: dict[tuple[Path, str], NDArray[np.float32]] = {}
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
        self.low_res_series.clear()
        self.static_fields.clear()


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
        self._low_file_set = frozenset(self.low_files)
        self.static_file = self._required_file(config.data.static_file)

        self.low_lat, self.low_lon = self._read_grid(
            self.low_files[0], config.data.low_res_variables
        )
        self.high_lat, self.high_lon = self._read_grid(
            self.high_files[0], config.data.high_res_variables
        )
        static_variables = ("elevation", "land_sea_mask")
        if config.data.static_feature_set == "terrain-mask-coast-distance-v1":
            static_variables += (COAST_DISTANCE_VARIABLE,)
        self.static_lat, self.static_lon = self._read_grid(self.static_file, static_variables[:2])
        self._validate_all_files()
        self.low_time_locations = self._collect_times(self.low_files)
        self.high_time_locations = self._collect_times(self.high_files)
        self._high_res_cache: dict[tuple[Path, str], NDArray[np.float32]] = {}
        self._high_res_cache_pending_log = False
        self.split_times: dict[str, list[np.datetime64]] = {}
        self.split_dropped: dict[str, int] = {}
        self._build_split_index()

    def __getstate__(self) -> dict[str, Any]:
        """Omit fork-shared high-resolution arrays if a dataset must be pickled."""

        state = dict(self.__dict__)
        state["_high_res_cache"] = {}
        state["_high_res_cache_pending_log"] = False
        return state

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
                required_static = ["elevation", "land_sea_mask"]
                if self.config.data.static_feature_set == "terrain-mask-coast-distance-v1":
                    required_static.append(COAST_DISTANCE_VARIABLE)
                for name in required_static:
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
                    if name != COAST_DISTANCE_VARIABLE and not np.all(np.isfinite(values)):
                        raise MissingDataError(
                            f"{self.static_file}:{name} contains non-finite values."
                        )
                mask_values = np.asarray(dataset["land_sea_mask"].values)
                if not np.all(np.isin(mask_values, (0.0, 1.0))):
                    raise DataValidationError(
                        "land_sea_mask must contain only binary values 0 and 1."
                    )
                if COAST_DISTANCE_VARIABLE in required_static:
                    distance = np.asarray(dataset[COAST_DISTANCE_VARIABLE].values)
                    sea = mask_values == 0
                    if not np.all(np.isfinite(distance[sea])) or np.any(distance[sea] < 0):
                        raise DataValidationError(
                            "distance_to_coast must be finite and non-negative over sea cells."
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

    def ensure_high_res_cached(self, times: Iterable[np.datetime64]) -> None:
        """Load only high-resolution arrays needed by ``times`` before worker fork."""

        if not self.config.data.cache_high_res:
            return
        missing_by_path: dict[Path, set[str]] = defaultdict(set)
        for timestamp in times:
            location = self.high_time_locations.get(timestamp)
            if location is None:
                raise MissingDataError(f"No high-resolution target time for {timestamp}.")
            path, _ = location
            for variable in self.config.data.high_res_variables:
                if (path, variable) not in self._high_res_cache:
                    missing_by_path[path].add(variable)

        for path, variables in missing_by_path.items():
            try:
                with xr.open_dataset(path, engine="netcdf4", decode_times=True) as dataset:
                    expected_shape = (dataset.sizes["time"], *self.shape)
                    for variable in sorted(variables):
                        try:
                            field = dataset[variable]
                            if "height" in field.dims:
                                field = field.isel(height=0)
                            loaded = field.transpose("time", "lat", "lon").load()
                            values = np.asarray(loaded.values, dtype=np.float32)
                        except Exception as exc:
                            raise DataValidationError(
                                f"Cannot cache high-resolution {variable} from {path}: {exc}"
                            ) from exc
                        if values.shape != expected_shape:
                            raise DataValidationError(
                                f"Cached high-resolution {variable} from {path} has shape "
                                f"{values.shape}, expected {expected_shape}."
                            )
                        self._high_res_cache[(path, variable)] = values
            except DataValidationError:
                raise
            except Exception as exc:
                raise DataValidationError(
                    f"Cannot cache high-resolution data from {path}: {exc}"
                ) from exc
            self._high_res_cache_pending_log = True

    def log_high_res_cache_summary(self) -> None:
        """Log one concise summary for newly completed parent-process HR preloads."""

        if not self._high_res_cache_pending_log:
            return
        paths = {path for path, _ in self._high_res_cache}
        variables = {variable for _, variable in self._high_res_cache}
        size_gib = sum(values.nbytes for values in self._high_res_cache.values()) / (1024**3)
        # The CLI does not change root logging from its WARNING default, so use
        # WARNING to ensure this one-time memory notice remains visible.
        _LOGGER.warning(
            "High-resolution target cache ready: %d file(s), %d variable(s), "
            "%d array(s), approximately %.2f GiB.",
            len(paths),
            len(variables),
            len(self._high_res_cache),
            size_gib,
        )
        self._high_res_cache_pending_log = False

    def _load_low_res_series(
        self, dataset: xr.Dataset, path: Path, variable: str
    ) -> NDArray[np.float32]:
        try:
            field = dataset[variable]
            if "height" in field.dims:
                field = field.isel(height=0)
            loaded = field.transpose("time", "lat", "lon").load()
            return np.asarray(loaded.values, dtype=np.float32)
        except Exception as exc:
            raise DataValidationError(
                f"Cannot cache {variable} from low-resolution file {path}: {exc}"
            ) from exc

    def _slice_field(
        self,
        files: _WorkerFiles,
        path: Path,
        variable: str,
        time_index: int | None,
    ) -> NDArray[np.float32]:
        if (
            self.config.data.cache_high_res
            and time_index is not None
            and (path, variable) in self._high_res_cache
        ):
            try:
                values = self._high_res_cache[(path, variable)][time_index]
            except Exception as exc:
                raise DataValidationError(
                    f"Cannot read cached high-resolution {variable} at time index "
                    f"{time_index} from {path}: {exc}"
                ) from exc
            if values.shape != self.shape:
                raise DataValidationError(
                    f"Cached high-resolution {variable} from {path} has slice shape "
                    f"{values.shape}, expected {self.shape}."
                )
            if not np.all(np.isfinite(values)):
                count = int(np.size(values) - np.isfinite(values).sum())
                raise MissingDataError(
                    f"{path}:{variable} at time index {time_index} contains "
                    f"{count} non-finite values."
                )
            return values

        dataset = files.get(path)
        if self.config.data.cache_low_res and path in self._low_file_set and time_index is not None:
            cache_key = (path, variable)
            if cache_key not in files.low_res_series:
                files.low_res_series[cache_key] = self._load_low_res_series(dataset, path, variable)
            expected_shape = (dataset.sizes["lat"], dataset.sizes["lon"])
            try:
                values = files.low_res_series[cache_key][time_index]
            except Exception as exc:
                raise DataValidationError(
                    f"Cannot read {variable} at time index {time_index} from {path}: {exc}"
                ) from exc
            if values.shape != expected_shape:
                raise DataValidationError(
                    f"Read {variable} from {path} with shape {values.shape}, "
                    f"expected {expected_shape}."
                )
            if not np.all(np.isfinite(values)):
                count = int(np.size(values) - np.isfinite(values).sum())
                raise MissingDataError(
                    f"{path}:{variable} at time index {time_index} contains "
                    f"{count} non-finite values."
                )
            return values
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
    ) -> tuple[
        NDArray[np.float32],
        NDArray[np.float32],
        NDArray[np.float32],
        NDArray[np.float32],
        NDArray[np.float32] | None,
    ]:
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
        distance = (
            self._load_static_field(files, COAST_DISTANCE_VARIABLE, allow_land_nan=True)
            if self.config.data.static_feature_set == "terrain-mask-coast-distance-v1"
            else None
        )
        if distance is not None:
            sea = mask <= 0.5
            if not np.all(np.isfinite(distance[sea])) or np.any(distance[sea] < 0):
                raise DataValidationError(
                    "distance_to_coast must be finite and non-negative over sea cells."
                )
        if not np.all(np.isin(mask, (0.0, 1.0))):
            raise DataValidationError("land_sea_mask must contain only binary values 0 and 1.")
        return np.stack(history, axis=0), target, elevation, mask, distance

    def _load_static_field(
        self, files: _WorkerFiles, variable: str, *, allow_land_nan: bool = False
    ) -> NDArray[np.float32]:
        dataset = files.get(self.static_file)
        cache_key = (self.static_file, variable)
        cached = files.static_fields.get(cache_key)
        if cached is not None:
            if cached.shape != self.shape:
                raise DataValidationError(
                    f"Aligned static field {variable} has shape {cached.shape}, "
                    f"expected {self.shape}."
                )
            if not allow_land_nan and not np.all(np.isfinite(cached)):
                raise MissingDataError(f"{self.static_file}:{variable} contains non-finite values.")
            return cached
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
        if not allow_land_nan and not np.all(np.isfinite(values)):
            raise MissingDataError(f"{self.static_file}:{variable} contains non-finite values.")
        files.static_fields[cache_key] = values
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
        if self.catalog.config.data.cache_high_res and split in {"train", "val"}:
            self.catalog.ensure_high_res_cached(self.times)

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
        history, target, elevation, mask, distance = self.catalog.load_sample_arrays(
            target_time, self._worker_files()
        )
        log_elevation = np.sign(elevation) * np.log1p(np.abs(elevation))
        land = mask > 0.5
        if distance is not None:
            log_distance = np.where(
                np.isfinite(distance), np.log1p(np.maximum(distance, 0.0) / 1000.0), 0.0
            )
        else:
            log_distance = None
        if log_distance is None:
            distance_for_model = np.zeros_like(mask, dtype=np.float32)
        if self.statistics is None:
            wind_for_model = history.transpose(0, 1, 2, 3).copy()
            terrain_for_model = np.where(land, log_elevation, 0.0)
            distance_for_model = (
                np.where(~land, log_distance, 0.0) if log_distance is not None else None
            )
            target_for_model = target
            baseline_for_model = history[-1].copy()
        else:
            if (
                self.catalog.config.data.static_feature_set == "terrain-mask-coast-distance-v1"
                and self.statistics.coast_distance is None
            ):
                raise DataValidationError(
                    "Coast-distance statistics are required for the configured static feature set."
                )
            input_means = np.array(
                [self.statistics.input_wind.u_mean, self.statistics.input_wind.v_mean],
                dtype=np.float32,
            )[None, :, None, None]
            input_stds = np.array(
                [self.statistics.input_wind.u_std, self.statistics.input_wind.v_std],
                dtype=np.float32,
            )[None, :, None, None]
            target_means = np.array(
                [self.statistics.target_wind.u_mean, self.statistics.target_wind.v_mean],
                dtype=np.float32,
            )[None, :, None, None]
            target_stds = np.array(
                [self.statistics.target_wind.u_std, self.statistics.target_wind.v_std],
                dtype=np.float32,
            )[None, :, None, None]
            wind_for_model = (history - input_means) / input_stds
            target_for_model = (target - target_means[0]) / target_stds[0]
            baseline_for_model = (history[-1] - target_means[0]) / target_stds[0]
            terrain_for_model = np.where(
                land,
                (log_elevation - self.statistics.terrain.mean) / self.statistics.terrain.std,
                0.0,
            )
            distance_for_model = (
                np.where(
                    ~land,
                    (log_distance - self.statistics.coast_distance.mean)
                    / self.statistics.coast_distance.std,
                    0.0,
                )
                if log_distance is not None and self.statistics.coast_distance is not None
                else None
            )

        if distance_for_model is None:
            distance_for_model = np.zeros_like(mask, dtype=np.float32)

        result: dict[str, torch.Tensor] = {
            "wind": torch.from_numpy(np.ascontiguousarray(wind_for_model, dtype=np.float32)),
            "terrain": torch.from_numpy(
                np.ascontiguousarray(terrain_for_model[None, :, :], dtype=np.float32)
            ),
            "mask": torch.from_numpy(np.ascontiguousarray(mask[None, :, :], dtype=np.float32)),
            "target": torch.from_numpy(np.ascontiguousarray(target_for_model, dtype=np.float32)),
            "baseline": torch.from_numpy(
                np.ascontiguousarray(baseline_for_model, dtype=np.float32)
            ),
            "raw_target": torch.from_numpy(np.ascontiguousarray(target, dtype=np.float32)),
            "raw_baseline": torch.from_numpy(
                np.ascontiguousarray(history[-1].copy(), dtype=np.float32)
            ),
            "time_features": torch.from_numpy(periodic_time_features(target_time)),
        }
        if self.catalog.config.data.static_feature_set == "terrain-mask-coast-distance-v1":
            result["distance"] = torch.from_numpy(
                np.ascontiguousarray(distance_for_model[None, :, :], dtype=np.float32)
            )
        return result

    def __repr__(self) -> str:
        return f"UVDownscalerDataset(split={self.split!r}, samples={len(self)}, shape={self.catalog.shape})"


def _merge_moments(
    count: int,
    mean: float,
    m2: float,
    values: NDArray[np.float64],
    *,
    weights: NDArray[np.float64] | None = None,
) -> tuple[int, float, float]:
    """Merge a finite batch into population Welford moments."""

    flat = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(flat)):
        raise MissingDataError("Non-finite values prevent normalization statistics.")
    if weights is None:
        batch_count = int(flat.size)
        batch_mean = float(flat.mean())
        batch_m2 = float(np.square(flat - batch_mean, dtype=np.float64).sum())
    else:
        if flat.ndim < 1 or len(weights) != flat.shape[0]:
            raise ValueError("weights must match the first dimension of values")
        repeated = np.asarray(weights, dtype=np.float64).reshape((-1,) + (1,) * (flat.ndim - 1))
        batch_count = int(repeated.sum() * int(np.prod(flat.shape[1:])))
        batch_mean = float((flat * repeated).sum(dtype=np.float64) / batch_count)
        batch_m2 = float((np.square(flat - batch_mean) * repeated).sum(dtype=np.float64))
    if batch_count == 0:
        return count, mean, m2
    if count == 0:
        return batch_count, batch_mean, batch_m2
    total = count + batch_count
    delta = batch_mean - mean
    return (
        total,
        mean + delta * batch_count / total,
        m2 + batch_m2 + delta * delta * count * batch_count / total,
    )


def _load_time_chunk(
    dataset: xr.Dataset, variable: str, indices: NDArray[np.intp]
) -> NDArray[np.float64]:
    """Load a time chunk with the same height and dimension semantics as random access."""

    field = dataset[variable].isel(time=indices)
    if "height" in field.dims:
        field = field.isel(height=0)
    return np.asarray(field.transpose("time", "lat", "lon").load().values, dtype=np.float64)


def compute_training_statistics(catalog: NetCDFCatalog) -> TrainingStatistics:
    """Compute input, target, and land-only terrain statistics from training data."""

    config = catalog.config
    target_count_u = target_count_v = 0
    target_mean_u = target_mean_v = target_m2_u = target_m2_v = 0.0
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
                u = _load_time_chunk(dataset, config.data.high_res_variables[0], time_indices)
                v = _load_time_chunk(dataset, config.data.high_res_variables[1], time_indices)
                if not np.all(np.isfinite(u)) or not np.all(np.isfinite(v)):
                    raise MissingDataError(f"Non-finite target wind in {path} prevents statistics.")
                target_count_u, target_mean_u, target_m2_u = _merge_moments(
                    target_count_u, target_mean_u, target_m2_u, u
                )
                target_count_v, target_mean_v, target_m2_v = _merge_moments(
                    target_count_v, target_mean_v, target_m2_v, v
                )
    if target_count_u == 0 or target_count_u != target_count_v:
        raise DataValidationError("No target samples belong to the configured training years.")
    target_std_u = math.sqrt(max(target_m2_u / target_count_u, 0.0))
    target_std_v = math.sqrt(max(target_m2_v / target_count_v, 0.0))
    if min(target_std_u, target_std_v) <= np.finfo(np.float32).eps:
        raise DataValidationError("Training wind standard deviation is numerically zero.")

    input_count_u = input_count_v = 0
    input_mean_u = input_mean_v = input_m2_u = input_m2_v = 0.0
    occurrences: dict[Path, Counter[int]] = defaultdict(Counter)
    for timestamp in catalog.times_for_split("train"):
        for offset in range(config.data.history_hours, -1, -1):
            location = catalog.low_time_locations.get(timestamp - np.timedelta64(offset, "h"))
            if location is None:
                raise MissingDataError(f"No low-resolution source time for {timestamp}.")
            path, time_index = location
            occurrences[path][time_index] += 1
    for path, counts in occurrences.items():
        with xr.open_dataset(path, engine="netcdf4", decode_times=True) as dataset:
            indices = np.asarray(sorted(counts), dtype=np.intp)
            for start in range(0, indices.size, config.data.stats_chunk_times):
                selected = indices[start : start + config.data.stats_chunk_times]
                multiplicity = np.asarray(
                    [counts[int(index)] for index in selected], dtype=np.float64
                )
                u = _load_time_chunk(dataset, config.data.low_res_variables[0], selected)
                v = _load_time_chunk(dataset, config.data.low_res_variables[1], selected)
                if not np.all(np.isfinite(u)) or not np.all(np.isfinite(v)):
                    raise MissingDataError(f"Non-finite input wind in {path} prevents statistics.")
                input_count_u, input_mean_u, input_m2_u = _merge_moments(
                    input_count_u,
                    input_mean_u,
                    input_m2_u,
                    u,
                    weights=multiplicity,
                )
                input_count_v, input_mean_v, input_m2_v = _merge_moments(
                    input_count_v,
                    input_mean_v,
                    input_m2_v,
                    v,
                    weights=multiplicity,
                )
    if input_count_u == 0 or input_count_u != input_count_v:
        raise DataValidationError("No low-resolution input values belong to training samples.")
    input_std_u = math.sqrt(max(input_m2_u / input_count_u, 0.0))
    input_std_v = math.sqrt(max(input_m2_v / input_count_v, 0.0))
    if min(input_std_u, input_std_v) <= np.finfo(np.float32).eps:
        raise DataValidationError("Training input wind standard deviation is numerically zero.")

    with xr.open_dataset(catalog.static_file, engine="netcdf4") as dataset:
        elevation = np.asarray(dataset["elevation"].load().values, dtype=np.float64)
        static_mask = np.asarray(dataset["land_sea_mask"].load().values, dtype=np.float64)
        distance = (
            np.asarray(dataset[COAST_DISTANCE_VARIABLE].load().values, dtype=np.float64)
            if config.data.static_feature_set == "terrain-mask-coast-distance-v1"
            else None
        )
    if not np.all(np.isfinite(elevation)):
        raise MissingDataError(
            "Elevation contains non-finite values; terrain statistics are invalid."
        )
    lat_indices = _static_coordinate_indices(
        catalog.static_lat, catalog.high_lat, coordinate_name="lat", static_path=catalog.static_file
    )
    lon_indices = _static_coordinate_indices(
        catalog.static_lon, catalog.high_lon, coordinate_name="lon", static_path=catalog.static_file
    )
    elevation = elevation[np.ix_(lat_indices, lon_indices)]
    static_mask = static_mask[np.ix_(lat_indices, lon_indices)]
    if distance is not None:
        distance = distance[np.ix_(lat_indices, lon_indices)]
    transformed = np.sign(elevation) * np.log1p(np.abs(elevation))
    land_values = transformed[static_mask > 0.5]
    if land_values.size == 0:
        raise DataValidationError("No land cells are available for terrain statistics.")
    _, terrain_mean, terrain_m2 = _merge_moments(0, 0.0, 0.0, land_values)
    terrain_std = math.sqrt(max(terrain_m2 / land_values.size, 0.0))
    if terrain_std <= np.finfo(np.float32).eps:
        raise DataValidationError("Transformed terrain standard deviation is numerically zero.")
    coast_stats = None
    if distance is not None:
        sea_values = distance[static_mask <= 0.5]
        if sea_values.size == 0:
            raise DataValidationError("No sea cells are available for coast-distance statistics.")
        if not np.all(np.isfinite(sea_values)) or np.any(sea_values < 0):
            raise DataValidationError(
                "Distance to coast must be finite and non-negative over sea cells."
            )
        transformed_distance = np.log1p(sea_values / 1000.0)
        _, distance_mean, distance_m2 = _merge_moments(0, 0.0, 0.0, transformed_distance)
        distance_std = math.sqrt(max(distance_m2 / transformed_distance.size, 0.0))
        if distance_std <= np.finfo(np.float32).eps:
            raise DataValidationError(
                "Transformed coast-distance standard deviation is numerically zero."
            )
        coast_stats = CoastDistanceStatistics(distance_mean, distance_std)
    return TrainingStatistics(
        input_wind=WindStatistics(input_mean_u, input_std_u, input_mean_v, input_std_v),
        target_wind=WindStatistics(target_mean_u, target_std_u, target_mean_v, target_std_v),
        terrain=TerrainStatistics(terrain_mean, terrain_std),
        coast_distance=coast_stats,
    )


def _statistics_path(config: ProjectConfig) -> Path:
    return Path(config.data.statistics_file).expanduser()


def statistics_provenance(catalog: NetCDFCatalog) -> dict[str, Any]:
    """Return deterministic metadata identifying the data used for statistics."""

    low_paths = {
        catalog.low_time_locations[timestamp - np.timedelta64(offset, "h")][0]
        for timestamp in catalog.times_for_split("train")
        for offset in range(catalog.config.data.history_hours, -1, -1)
    }
    high_paths = {
        catalog.root / catalog.config.data.high_res_template.format(year=year)
        for year in catalog.config.split.train_years
    }
    paths = [*sorted(low_paths), *sorted(high_paths), catalog.static_file]
    return {
        "normalization_version": NORMALIZATION_VERSION,
        "static_feature_set": catalog.config.data.static_feature_set,
        "train_years": list(catalog.config.split.train_years),
        "low_res_variables": list(catalog.config.data.low_res_variables),
        "high_res_variables": list(catalog.config.data.high_res_variables),
        "history_hours": catalog.config.data.history_hours,
        "low_grid": {"lat": catalog.low_lat.tolist(), "lon": catalog.low_lon.tolist()},
        "high_grid": {"lat": catalog.high_lat.tolist(), "lon": catalog.high_lon.tolist()},
        "static_grid": {"lat": catalog.static_lat.tolist(), "lon": catalog.static_lon.tolist()},
        "files": [
            {
                "path": path.name,
                "size": path.stat().st_size,
                "mtime_ns": path.stat().st_mtime_ns,
            }
            for path in paths
        ],
    }


def save_statistics(catalog: NetCDFCatalog, statistics: TrainingStatistics) -> Path:
    """Atomically save statistics and provenance to the configured local JSON path."""

    destination = _statistics_path(catalog.config)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": STATISTICS_SCHEMA_VERSION,
        "provenance": statistics_provenance(catalog),
        "statistics": statistics.to_dict(),
    }
    fd, temporary_name = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, destination)
    except Exception:
        with contextlib.suppress(OSError):
            os.unlink(temporary_name)
        raise
    return destination


def load_statistics(catalog: NetCDFCatalog, *, required: bool = True) -> TrainingStatistics | None:
    """Load and strictly validate cached statistics for the current catalog."""

    source = _statistics_path(catalog.config)
    if not source.is_file():
        if required:
            raise DataValidationError(
                f"Statistics cache does not exist: {source}. Run `uvdownscaler prepare-statistics`."
            )
        return None
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("statistics cache top level must be a JSON object")
        if payload.get("schema_version") != STATISTICS_SCHEMA_VERSION:
            raise ValueError("unsupported statistics schema")
        expected = statistics_provenance(catalog)
        if payload.get("provenance") != expected:
            raise ValueError("statistics provenance does not match current data/configuration")
        statistics = TrainingStatistics.from_dict(payload["statistics"])
    except (
        OSError,
        json.JSONDecodeError,
        KeyError,
        TypeError,
        ValueError,
        DataValidationError,
    ) as exc:
        raise DataValidationError(
            f"Invalid statistics cache {source}: {exc}. Run `uvdownscaler prepare-statistics --force`."
        ) from exc
    return statistics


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
        "model_channels": model_channel_order(config),
        "static_feature_set": config.data.static_feature_set,
        "static_variables": [
            "elevation",
            "land_sea_mask",
            *(
                [COAST_DISTANCE_VARIABLE]
                if config.data.static_feature_set == "terrain-mask-coast-distance-v1"
                else []
            ),
        ],
        "grid_convention": GRID_CONVENTION,
        "time_feature_version": TIME_FEATURE_VERSION,
        "time_feature_order": list(TIME_FEATURE_ORDER),
        "normalization_version": NORMALIZATION_VERSION,
        "terrain_normalization": "land_only_signed_log1p_sea_zero",
        "coast_distance_normalization": (
            "sea_only_log1p_km_zscore_land_zero"
            if config.data.static_feature_set == "terrain-mask-coast-distance-v1"
            else None
        ),
        "static_fingerprint": static_file_fingerprint(config),
    }


def static_file_fingerprint(config: ProjectConfig, feature_set: str | None = None) -> str:
    """Hash coordinates and selected static arrays without path or NetCDF metadata."""

    path = Path(config.data.root).expanduser().resolve() / config.data.static_file
    digest = hashlib.sha256()
    try:
        with xr.open_dataset(path, engine="netcdf4") as dataset:
            names = ["elevation", "land_sea_mask"]
            selected_feature_set = feature_set or config.data.static_feature_set
            if selected_feature_set == "terrain-mask-coast-distance-v1":
                names.append(COAST_DISTANCE_VARIABLE)
            for name in ("lat", "lon", *names):
                if name in dataset.coords:
                    values = np.asarray(dataset[name].load().values)
                else:
                    values = np.asarray(dataset[name].load().values)
                canonical = np.asarray(values, dtype="<f8")
                digest.update(name.encode("utf-8"))
                digest.update(np.asarray(canonical.shape, dtype="<i8").tobytes())
                digest.update(canonical.tobytes(order="C"))
    except Exception as exc:
        raise DataValidationError(f"Cannot fingerprint static file {path}: {exc}") from exc
    return digest.hexdigest()


def static_feature_names(feature_set: str) -> tuple[str, ...]:
    """Return required dataset keys in the exact static channel order."""

    if feature_set == "terrain-mask-v1":
        return ("terrain", "mask")
    if feature_set == "terrain-mask-coast-distance-v1":
        return ("terrain", "mask", "distance")
    raise DataValidationError(f"Unknown static feature set: {feature_set!r}.")


def validate_feature_batch(batch: dict[str, torch.Tensor], feature_set: str) -> None:
    """Validate all required static tensors before constructing model conditions."""

    required = static_feature_names(feature_set)
    missing = [name for name in required if name not in batch]
    if missing:
        raise DataValidationError(
            f"Batch is missing required static feature channels for {feature_set}: {missing}."
        )
    for name in required:
        value = batch[name]
        if value.ndim != 4 or value.shape[1] != 1:
            raise DataValidationError(f"Batch static feature {name!r} must be [B,1,H,W].")


CHANNEL_ORDER = [
    "u_t-2",
    "v_t-2",
    "u_t-1",
    "v_t-1",
    "u_t",
    "v_t",
    "terrain_land_signed_log1p_normalized_sea_zero",
    "land_sea_mask",
]


def model_channel_order(config: ProjectConfig) -> list[str]:
    """Return the exact model input channel order for a configured feature set."""

    channels = list(CHANNEL_ORDER)
    if config.data.static_feature_set == "terrain-mask-coast-distance-v1":
        channels.append("coast_distance_sea_log1p_km_normalized_land_zero")
    return channels
