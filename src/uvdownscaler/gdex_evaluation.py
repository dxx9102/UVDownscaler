"""GDEX reference alignment, metrics, and deterministic case selection."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypedDict, cast

import numpy as np
import xarray as xr
from numpy.typing import ArrayLike, NDArray

from uvdownscaler.errors import CheckpointCompatibilityError, DataValidationError

REGION_NAMES = ("all", "land", "sea")
PAIRED_METRIC_KEYS = ("vector_rmse", "wind_speed_rmse", "wind_direction_rmse_deg")
_MASK_VALUES = (-1, 0, 1)
_WIND_UNITS = frozenset({"m/s", "m*s-1", "ms-1", "m*s^-1", "ms^-1"})
_STATIC_COORDINATE_TOLERANCE_DEGREES = 1.0e-5


@dataclass(frozen=True)
class GdexReferenceSource:
    """Validated GDEX fields on their native latitude-longitude grid."""

    path: Path
    times: NDArray[np.datetime64]
    latitude: NDArray[np.float64]
    longitude: NDArray[np.float64]
    u10: NDArray[np.float32]
    v10: NDArray[np.float32]


@dataclass(frozen=True)
class GdexInterpolatedField:
    """GDEX physical wind components spatially interpolated to a model grid."""

    source_path: Path
    times: NDArray[np.datetime64]
    latitude: NDArray[np.float64]
    longitude: NDArray[np.float64]
    u10: NDArray[np.float32]
    v10: NDArray[np.float32]
    valid: NDArray[np.bool_]
    boundary_mode: str
    boundary_extension: dict[str, Any]


@dataclass(frozen=True)
class StaticGrid:
    """Model grid and land/sea mask loaded from the specified static file."""

    path: Path
    latitude: NDArray[np.float64]
    longitude: NDArray[np.float64]
    land_sea_mask: NDArray[np.int8]


@dataclass(frozen=True)
class ExactTimeAlignment:
    """Exact UTC timestamp intersection without temporal interpolation."""

    start: np.datetime64
    end: np.datetime64
    gdex_times: NDArray[np.datetime64]
    model_times: NDArray[np.datetime64]
    matched_times: NDArray[np.datetime64]
    gdex_original_indices: NDArray[np.intp]
    model_original_indices: NDArray[np.intp]
    matched_gdex_indices: NDArray[np.intp]
    matched_model_indices: NDArray[np.intp]

    def summary(self) -> dict[str, Any]:
        """Return JSON-safe counts and endpoints for report provenance."""

        return {
            "start": _format_timestamp(self.start),
            "end": _format_timestamp(self.end),
            "end_exclusive": True,
            "gdex_times_in_window": int(self.gdex_times.size),
            "model_times_in_window": int(self.model_times.size),
            "matched_times": int(self.matched_times.size),
            "gdex_only_times": int(self.gdex_times.size - self.matched_times.size),
            "model_only_times": int(self.model_times.size - self.matched_times.size),
            "first_matched_time": (
                _format_timestamp(self.matched_times[0]) if self.matched_times.size else None
            ),
            "last_matched_time": (
                _format_timestamp(self.matched_times[-1]) if self.matched_times.size else None
            ),
            "temporal_interpolation": False,
        }


@dataclass(frozen=True)
class SampleTruthMetrics:
    """Compact deterministic sample score used to rank representative cases."""

    vector_rmse: float | None
    wind_speed_rmse: float | None
    mean_truth_speed: float | None
    valid_cells: int


@dataclass(frozen=True)
class D1CaseRecord:
    """Deterministic-only per-sample metadata eligible for case selection."""

    index: int
    timestamp: np.datetime64
    vector_rmse: float
    mean_truth_speed: float


class GdexRegionResult(TypedDict):
    """JSON-safe pooled metric payload with explicit denominator counts."""

    samples: int
    cells: int
    direction_cells: int
    vector_rmse: float | None
    wind_speed_rmse: float | None
    wind_direction_rmse_deg: float | None


def _to_utc_timestamp(value: str | np.datetime64 | datetime) -> np.datetime64:
    """Normalize an ISO timestamp or datetime to timezone-naive UTC nanoseconds."""

    if isinstance(value, np.datetime64):
        if np.isnat(value):
            raise ValueError("Timestamp cannot be NaT.")
        return value.astype("datetime64[ns]")
    if isinstance(value, datetime):
        normalized = value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
        return np.datetime64(normalized.replace(tzinfo=None), "ns")
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError("Timestamp cannot be empty.")
        iso_text = f"{text[:-1]}+00:00" if text.endswith(("Z", "z")) else text
        try:
            parsed = datetime.fromisoformat(iso_text)
        except ValueError as exc:
            raise ValueError(f"Invalid ISO-8601 timestamp: {value!r}.") from exc
        parsed = parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)
        return np.datetime64(parsed.replace(tzinfo=None), "ns")
    raise TypeError(f"Unsupported timestamp type: {type(value).__name__}.")


def _format_timestamp(value: np.datetime64) -> str:
    timestamp = np.datetime64(value, "ns")
    if np.isnat(timestamp):
        raise ValueError("Cannot format NaT as an evaluation timestamp.")
    if timestamp.astype("datetime64[s]").astype("datetime64[ns]") == timestamp:
        return str(timestamp.astype("datetime64[s]"))
    return str(timestamp)


def parse_utc_timestamp(value: str | np.datetime64 | datetime) -> np.datetime64:
    """Parse a supported ISO/datetime value to timezone-naive UTC nanoseconds."""

    return _to_utc_timestamp(value)


def _normalize_time_array(values: ArrayLike, name: str) -> NDArray[np.datetime64]:
    raw = np.asarray(values)
    if raw.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")
    if raw.size == 0:
        return np.empty(0, dtype="datetime64[ns]")
    if not np.issubdtype(raw.dtype, np.datetime64):
        try:
            normalized = np.asarray(
                [_to_utc_timestamp(cast(str | np.datetime64 | datetime, item)) for item in raw],
                dtype="datetime64[ns]",
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must contain valid datetime values: {exc}") from exc
    else:
        normalized = raw.astype("datetime64[ns]")
    if np.any(np.isnat(normalized)):
        raise ValueError(f"{name} contains NaT.")
    if np.unique(normalized).size != normalized.size:
        raise ValueError(f"{name} contains duplicate timestamps.")
    return normalized


def _validate_source_axis(values: ArrayLike, name: str) -> NDArray[np.float64]:
    axis = np.asarray(values, dtype=np.float64)
    if axis.ndim != 1 or axis.size < 2:
        raise ValueError(f"Source {name} must be one-dimensional with at least two values.")
    if not np.all(np.isfinite(axis)):
        raise ValueError(f"Source {name} contains non-finite values.")
    differences = np.diff(axis)
    if not (np.all(differences > 0.0) or np.all(differences < 0.0)):
        raise ValueError(f"Source {name} must be strictly monotonic with unique values.")
    absolute_steps = np.abs(differences)
    first_step = float(absolute_steps[0])
    tolerance = max(first_step * 1.0e-6, 1.0e-10)
    if not np.allclose(absolute_steps, first_step, rtol=0.0, atol=tolerance):
        raise ValueError(f"Source {name} coordinates must have uniform spacing.")
    return axis


def _validate_target_axis(values: ArrayLike, name: str) -> NDArray[np.float64]:
    axis = np.asarray(values, dtype=np.float64)
    if axis.ndim != 1 or axis.size < 1:
        raise ValueError(f"Target {name} must be one-dimensional and non-empty.")
    if not np.all(np.isfinite(axis)):
        raise ValueError(f"Target {name} contains non-finite values.")
    if np.unique(axis).size != axis.size:
        raise ValueError(f"Target {name} coordinates must be unique.")
    return axis


def _normalize_wind_unit(unit: str) -> str:
    return "".join(unit.lower().split()).replace("**", "^")


def _validate_wind_units(dataset: xr.Dataset, variable: str) -> None:
    if variable not in dataset.variables:
        raise DataValidationError(f"GDEX file is missing variable {variable!r}.")
    units = dataset[variable].attrs.get("units")
    if not isinstance(units, str) or _normalize_wind_unit(units) not in _WIND_UNITS:
        raise DataValidationError(
            f"GDEX variable {variable!r} must declare wind speed units of m s-1; "
            f"received {units!r}."
        )


def _validate_wind_direction(dataset: xr.Dataset, variable: str, expected: str) -> None:
    standard_name = dataset[variable].attrs.get("standard_name")
    if standard_name is not None and standard_name != expected:
        raise DataValidationError(
            f"GDEX variable {variable!r} standard_name must be {expected!r}; "
            f"received {standard_name!r}."
        )


def load_gdex_reference(path: str | Path) -> GdexReferenceSource:
    """Load and validate GDEX physical u10/v10 fields without altering their grid."""

    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise DataValidationError(f"GDEX reference file does not exist: {source}")
    try:
        with xr.open_dataset(source, engine="netcdf4", decode_times=True) as dataset:
            for coordinate in ("time", "latitude", "longitude"):
                if coordinate not in dataset.coords:
                    raise DataValidationError(
                        f"GDEX file {source} is missing coordinate {coordinate!r}."
                    )
            _validate_wind_units(dataset, "u10")
            _validate_wind_units(dataset, "v10")
            _validate_wind_direction(dataset, "u10", "eastward_wind")
            _validate_wind_direction(dataset, "v10", "northward_wind")

            required_dims = {"time", "latitude", "longitude"}
            for variable in ("u10", "v10"):
                if set(dataset[variable].dims) != required_dims:
                    raise DataValidationError(
                        f"GDEX variable {variable!r} must span (time, latitude, longitude); "
                        f"received dimensions {dataset[variable].dims}."
                    )

            latitude = _validate_source_axis(dataset["latitude"].values, "latitude")
            longitude = _validate_source_axis(dataset["longitude"].values, "longitude")
            times = _normalize_time_array(dataset["time"].values, "GDEX time")
            expected_shape = (times.size, latitude.size, longitude.size)
            for variable in ("u10", "v10"):
                field = dataset[variable]
                if (
                    field.sizes["time"] != times.size
                    or field.sizes["latitude"] != latitude.size
                    or (field.sizes["longitude"] != longitude.size)
                ):
                    raise DataValidationError(
                        f"GDEX variable {variable!r} shape {field.shape} does not match "
                        f"coordinates {expected_shape}."
                    )
            u10 = np.asarray(
                dataset["u10"].transpose("time", "latitude", "longitude").values,
                dtype=np.float32,
            )
            v10 = np.asarray(
                dataset["v10"].transpose("time", "latitude", "longitude").values,
                dtype=np.float32,
            )
    except DataValidationError:
        raise
    except Exception as exc:
        raise DataValidationError(f"Cannot read GDEX reference {source}: {exc}") from exc
    return GdexReferenceSource(
        path=source,
        times=times,
        latitude=latitude,
        longitude=longitude,
        u10=u10,
        v10=v10,
    )


def validate_land_sea_mask(values: ArrayLike) -> NDArray[np.int8]:
    """Validate mask codes: 1 land, 0 sea, and -1 excluded."""

    array = np.asarray(values, dtype=np.float64)
    if array.ndim < 2:
        raise DataValidationError("land_sea_mask must have at least two spatial dimensions.")
    if not np.all(np.isfinite(array)):
        raise DataValidationError("land_sea_mask contains non-finite values.")
    if not np.all(np.isin(array, _MASK_VALUES)):
        unexpected = np.unique(array[~np.isin(array, _MASK_VALUES)]).tolist()
        raise DataValidationError(
            "land_sea_mask may contain only 1 (land), 0 (sea), and -1 (excluded); "
            f"received {unexpected}."
        )
    return array.astype(np.int8)


def load_static_grid(path: str | Path) -> StaticGrid:
    """Load exact model-grid coordinates and the required land/sea mask."""

    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise DataValidationError(f"Static grid file does not exist: {source}")
    try:
        with xr.open_dataset(source, engine="netcdf4") as dataset:
            for coordinate in ("lat", "lon"):
                if coordinate not in dataset.coords:
                    raise DataValidationError(
                        f"Static file {source} is missing coordinate {coordinate!r}."
                    )
            if "land_sea_mask" not in dataset.variables:
                raise DataValidationError(
                    f"Static file {source} is missing variable 'land_sea_mask'."
                )
            latitude = _validate_target_axis(dataset["lat"].values, "static latitude")
            longitude = _validate_target_axis(dataset["lon"].values, "static longitude")
            mask_field = dataset["land_sea_mask"]
            if set(mask_field.dims) != {"lat", "lon"}:
                raise DataValidationError(
                    "Static land_sea_mask must span dimensions (lat, lon); "
                    f"received {mask_field.dims}."
                )
            if (
                mask_field.sizes["lat"] != latitude.size
                or mask_field.sizes["lon"] != longitude.size
            ):
                raise DataValidationError(
                    f"Static land_sea_mask shape {mask_field.shape} does not match "
                    f"grid ({latitude.size}, {longitude.size})."
                )
            mask = validate_land_sea_mask(mask_field.transpose("lat", "lon").load().values)
    except DataValidationError:
        raise
    except Exception as exc:
        raise DataValidationError(f"Cannot read static grid file {source}: {exc}") from exc
    return StaticGrid(
        path=source,
        latitude=latitude,
        longitude=longitude,
        land_sea_mask=mask,
    )


def interpolate_uv_fields(
    source_u: ArrayLike,
    source_v: ArrayLike,
    source_lat: ArrayLike,
    source_lon: ArrayLike,
    target_lat: ArrayLike,
    target_lon: ArrayLike,
    *,
    boundary_mode: str = "reject",
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.bool_]]:
    """Bilinearly interpolate physical u/v fields without temporal extrapolation.

    ``boundary_mode='reject'`` forbids target coordinates outside the source range.
    ``boundary_mode='nearest'`` clamps only those outside coordinates to the nearest
    source edge node; the interior remains ordinary bilinear interpolation.
    """

    if boundary_mode not in {"reject", "nearest"}:
        raise ValueError("boundary_mode must be 'reject' or 'nearest'.")

    latitude = _validate_source_axis(source_lat, "latitude")
    longitude = _validate_source_axis(source_lon, "longitude")
    target_latitude = _validate_target_axis(target_lat, "latitude")
    target_longitude = _validate_target_axis(target_lon, "longitude")

    u = np.asarray(source_u, dtype=np.float64)
    v = np.asarray(source_v, dtype=np.float64)
    if u.ndim < 2 or v.ndim != u.ndim or u.shape != v.shape:
        raise ValueError(
            f"source_u and source_v must have identical shapes with at least two dimensions; "
            f"received {u.shape} and {v.shape}."
        )
    if u.shape[-2:] != (latitude.size, longitude.size):
        raise ValueError(
            f"Source field shape {u.shape} does not match source grid "
            f"({latitude.size}, {longitude.size})."
        )

    lat_order = np.argsort(latitude)
    lon_order = np.argsort(longitude)
    sorted_lat = latitude[lat_order]
    sorted_lon = longitude[lon_order]
    for targets, sorted_source, name in (
        (target_latitude, sorted_lat, "latitude"),
        (target_longitude, sorted_lon, "longitude"),
    ):
        source_step = float(sorted_source[1] - sorted_source[0])
        tolerance = max(abs(source_step) * 1.0e-6, 1.0e-10)
        target_outside = (
            targets.min() < sorted_source[0] - tolerance
            or targets.max() > sorted_source[-1] + tolerance
        )
        if target_outside and boundary_mode == "reject":
            raise ValueError(
                f"Target {name} range [{targets.min()}, {targets.max()}] lies outside the "
                f"GDEX source range [{sorted_source[0]}, {sorted_source[-1]}]; extrapolation is forbidden."
            )

    if boundary_mode == "nearest":
        target_latitude = np.clip(target_latitude, sorted_lat[0], sorted_lat[-1])
        target_longitude = np.clip(target_longitude, sorted_lon[0], sorted_lon[-1])
    lat_hi = np.searchsorted(sorted_lat, target_latitude, side="right").clip(1, sorted_lat.size - 1)
    lon_hi = np.searchsorted(sorted_lon, target_longitude, side="right").clip(
        1, sorted_lon.size - 1
    )
    lat_lo = lat_hi - 1
    lon_lo = lon_hi - 1
    weight_lat = (
        (target_latitude - sorted_lat[lat_lo]) / (sorted_lat[lat_hi] - sorted_lat[lat_lo])
    ).clip(0.0, 1.0)
    weight_lon = (
        (target_longitude - sorted_lon[lon_lo]) / (sorted_lon[lon_hi] - sorted_lon[lon_lo])
    ).clip(0.0, 1.0)

    sorted_u = u[..., lat_order, :][..., lon_order]
    sorted_v = v[..., lat_order, :][..., lon_order]
    row_lo = lat_lo[:, None]
    row_hi = lat_hi[:, None]
    col_lo = lon_lo[None, :]
    col_hi = lon_hi[None, :]
    u00 = sorted_u[..., row_lo, col_lo]
    u10 = sorted_u[..., row_hi, col_lo]
    u01 = sorted_u[..., row_lo, col_hi]
    u11 = sorted_u[..., row_hi, col_hi]
    v00 = sorted_v[..., row_lo, col_lo]
    v10 = sorted_v[..., row_hi, col_lo]
    v01 = sorted_v[..., row_lo, col_hi]
    v11 = sorted_v[..., row_hi, col_hi]

    valid = np.logical_and.reduce(
        [
            np.isfinite(u00),
            np.isfinite(u10),
            np.isfinite(u01),
            np.isfinite(u11),
            np.isfinite(v00),
            np.isfinite(v10),
            np.isfinite(v01),
            np.isfinite(v11),
        ]
    )
    weight_lat_broadcast = weight_lat[:, None]
    weight_lon_broadcast = weight_lon[None, :]
    w00 = (1.0 - weight_lat_broadcast) * (1.0 - weight_lon_broadcast)
    w10 = weight_lat_broadcast * (1.0 - weight_lon_broadcast)
    w01 = (1.0 - weight_lat_broadcast) * weight_lon_broadcast
    w11 = weight_lat_broadcast * weight_lon_broadcast

    def combine(
        c00: NDArray[np.float64],
        c10: NDArray[np.float64],
        c01: NDArray[np.float64],
        c11: NDArray[np.float64],
    ) -> NDArray[np.float32]:
        result = (
            np.where(valid, c00, 0.0) * w00
            + np.where(valid, c10, 0.0) * w10
            + np.where(valid, c01, 0.0) * w01
            + np.where(valid, c11, 0.0) * w11
        )
        return np.where(valid, result, np.nan).astype(np.float32)

    return combine(u00, u10, u01, u11), combine(v00, v10, v01, v11), valid


def interpolate_gdex_reference(
    reference: GdexReferenceSource,
    target_lat: ArrayLike,
    target_lon: ArrayLike,
    *,
    time_indices: ArrayLike | None = None,
    boundary_mode: str = "reject",
) -> GdexInterpolatedField:
    """Interpolate selected GDEX timestamps onto the specified target model grid."""

    if time_indices is None:
        indices = np.arange(reference.times.size, dtype=np.intp)
    else:
        raw_indices = np.asarray(time_indices)
        if raw_indices.ndim != 1 or raw_indices.size == 0:
            raise ValueError("time_indices must be a non-empty one-dimensional integer array.")
        if not np.issubdtype(raw_indices.dtype, np.integer):
            raise ValueError("time_indices must contain integers.")
        indices = raw_indices.astype(np.intp)
        if np.any(indices < 0) or np.any(indices >= reference.times.size):
            raise ValueError("time_indices contains an index outside the GDEX time coordinate.")
        if np.unique(indices).size != indices.size:
            raise ValueError("time_indices cannot contain duplicates.")
    latitude = _validate_target_axis(target_lat, "target latitude")
    longitude = _validate_target_axis(target_lon, "target longitude")
    source_latitude = reference.latitude
    source_longitude = reference.longitude
    boundary_extension: dict[str, Any] = {
        "mode": boundary_mode,
        "latitude": {
            "source_min": float(np.min(source_latitude)),
            "source_max": float(np.max(source_latitude)),
            "target_min": float(np.min(latitude)),
            "target_max": float(np.max(latitude)),
            "below_source_points": int(np.count_nonzero(latitude < np.min(source_latitude))),
            "above_source_points": int(np.count_nonzero(latitude > np.max(source_latitude))),
        },
        "longitude": {
            "source_min": float(np.min(source_longitude)),
            "source_max": float(np.max(source_longitude)),
            "target_min": float(np.min(longitude)),
            "target_max": float(np.max(longitude)),
            "below_source_points": int(np.count_nonzero(longitude < np.min(source_longitude))),
            "above_source_points": int(np.count_nonzero(longitude > np.max(source_longitude))),
        },
    }
    boundary_extension["latitude"]["outside_points"] = (
        boundary_extension["latitude"]["below_source_points"]
        + boundary_extension["latitude"]["above_source_points"]
    )
    boundary_extension["longitude"]["outside_points"] = (
        boundary_extension["longitude"]["below_source_points"]
        + boundary_extension["longitude"]["above_source_points"]
    )
    u10, v10, valid = interpolate_uv_fields(
        reference.u10[indices],
        reference.v10[indices],
        source_latitude,
        source_longitude,
        latitude,
        longitude,
        boundary_mode=boundary_mode,
    )
    return GdexInterpolatedField(
        source_path=reference.path,
        times=reference.times[indices].copy(),
        latitude=latitude.copy(),
        longitude=longitude.copy(),
        u10=u10,
        v10=v10,
        valid=valid,
        boundary_mode=boundary_mode,
        boundary_extension=boundary_extension,
    )


def align_exact_times(
    gdex_times: ArrayLike,
    model_times: ArrayLike,
    start: str | np.datetime64 | datetime,
    end: str | np.datetime64 | datetime,
) -> ExactTimeAlignment:
    """Intersect exact UTC timestamps in the half-open requested window."""

    start_timestamp = _to_utc_timestamp(start)
    end_timestamp = _to_utc_timestamp(end)
    if start_timestamp >= end_timestamp:
        raise ValueError("Evaluation start must be earlier than end.")
    gdex = _normalize_time_array(gdex_times, "GDEX times")
    model = _normalize_time_array(model_times, "model times")

    gdex_order = np.argsort(gdex, kind="stable")
    model_order = np.argsort(model, kind="stable")
    gdex_sorted = gdex[gdex_order]
    model_sorted = model[model_order]
    gdex_window_mask = (gdex_sorted >= start_timestamp) & (gdex_sorted < end_timestamp)
    model_window_mask = (model_sorted >= start_timestamp) & (model_sorted < end_timestamp)
    gdex_window = gdex_sorted[gdex_window_mask]
    model_window = model_sorted[model_window_mask]
    gdex_window_original = gdex_order[gdex_window_mask]
    model_window_original = model_order[model_window_mask]

    matched, gdex_window_indices, model_window_indices = np.intersect1d(
        gdex_window,
        model_window,
        assume_unique=True,
        return_indices=True,
    )
    return ExactTimeAlignment(
        start=start_timestamp,
        end=end_timestamp,
        gdex_times=gdex_window,
        model_times=model_window,
        matched_times=matched.astype("datetime64[ns]", copy=False),
        gdex_original_indices=gdex_window_original.astype(np.intp, copy=False),
        model_original_indices=model_window_original.astype(np.intp, copy=False),
        matched_gdex_indices=gdex_window_original[gdex_window_indices].astype(np.intp, copy=False),
        matched_model_indices=model_window_original[model_window_indices].astype(
            np.intp, copy=False
        ),
    )


def static_grid_fingerprint(grid: StaticGrid) -> str:
    """Hash canonical coordinates and mask bytes for run provenance."""

    digest = hashlib.sha256()
    digest.update(b"uvdownscaler-static-grid-v1\0")
    for name, values, dtype in (
        (b"latitude", grid.latitude, "<f8"),
        (b"longitude", grid.longitude, "<f8"),
        (b"land_sea_mask", grid.land_sea_mask, "i1"),
    ):
        payload = np.ascontiguousarray(values, dtype=np.dtype(dtype)).tobytes()
        digest.update(name)
        digest.update(np.asarray(values.shape, dtype="<i8").tobytes())
        digest.update(np.asarray([len(payload)], dtype="<u8").tobytes())
        digest.update(payload)
    return digest.hexdigest()


def _numpy_values(value: Any) -> NDArray[Any]:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def checkpoint_model_grid(
    payload: Mapping[str, Any],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Extract and validate the exact output coordinates stored in a checkpoint."""

    checkpoint_grid = payload.get("grid")
    if not isinstance(checkpoint_grid, Mapping):
        raise CheckpointCompatibilityError("Checkpoint is missing grid metadata.")
    if "latitude" not in checkpoint_grid or "longitude" not in checkpoint_grid:
        raise CheckpointCompatibilityError("Checkpoint grid metadata is missing coordinates.")
    raw_shape = checkpoint_grid.get("shape")
    if not isinstance(raw_shape, (list, tuple)) or len(raw_shape) != 2:
        raise CheckpointCompatibilityError(
            f"Checkpoint grid shape must contain two dimensions; received {raw_shape!r}."
        )
    try:
        shape = tuple(int(item) for item in raw_shape)
        latitude = _numpy_values(checkpoint_grid.get("latitude")).astype(np.float64)
        longitude = _numpy_values(checkpoint_grid.get("longitude")).astype(np.float64)
    except (TypeError, ValueError) as exc:
        raise CheckpointCompatibilityError(
            f"Checkpoint grid coordinates cannot be decoded: {exc}"
        ) from exc
    if latitude.ndim != 1 or longitude.ndim != 1 or shape != (latitude.size, longitude.size):
        raise CheckpointCompatibilityError(
            f"Checkpoint grid coordinates ({latitude.shape}, {longitude.shape}) do not "
            f"match declared shape {shape}."
        )
    _validate_target_axis(latitude, "checkpoint latitude")
    _validate_target_axis(longitude, "checkpoint longitude")
    return latitude.copy(), longitude.copy()


def _coordinate_alignment_indices(
    source: NDArray[np.float64], target: NDArray[np.float64], name: str
) -> NDArray[np.intp]:
    matches = np.isclose(
        source[:, None],
        target[None, :],
        rtol=0.0,
        atol=_STATIC_COORDINATE_TOLERANCE_DEGREES,
        equal_nan=False,
    )
    if (
        source.size != target.size
        or np.any(matches.sum(axis=0) != 1)
        or np.any(matches.sum(axis=1) != 1)
    ):
        raise DataValidationError(
            f"Static {name} coordinates cannot be aligned one-to-one with the model grid "
            f"within {_STATIC_COORDINATE_TOLERANCE_DEGREES:g} degrees."
        )
    return np.argmax(matches, axis=0).astype(np.intp)


def align_static_grid(
    static_grid: StaticGrid,
    model_latitude: ArrayLike,
    model_longitude: ArrayLike,
) -> StaticGrid:
    """Reorder the supplied static mask onto the exact model output coordinates."""

    target_latitude = _validate_target_axis(model_latitude, "model latitude")
    target_longitude = _validate_target_axis(model_longitude, "model longitude")
    lat_indices = _coordinate_alignment_indices(static_grid.latitude, target_latitude, "latitude")
    lon_indices = _coordinate_alignment_indices(
        static_grid.longitude, target_longitude, "longitude"
    )
    return StaticGrid(
        path=static_grid.path,
        latitude=target_latitude.copy(),
        longitude=target_longitude.copy(),
        land_sea_mask=static_grid.land_sea_mask[np.ix_(lat_indices, lon_indices)].copy(),
    )


def align_static_grid_to_checkpoint(
    static_grid: StaticGrid, payload: Mapping[str, Any]
) -> StaticGrid:
    """Align the required static mask to coordinates recorded by a checkpoint."""

    latitude, longitude = checkpoint_model_grid(payload)
    return align_static_grid(static_grid, latitude, longitude)


def validate_checkpoint_grid(payload: Mapping[str, Any], grid: StaticGrid) -> None:
    """Verify an aligned static grid exactly matches checkpoint output coordinates."""

    checkpoint_latitude, checkpoint_longitude = checkpoint_model_grid(payload)
    for key, actual, expected in (
        ("latitude", grid.latitude, checkpoint_latitude),
        ("longitude", grid.longitude, checkpoint_longitude),
    ):
        if actual.shape != expected.shape or not np.allclose(
            actual, expected, rtol=0.0, atol=1.0e-12, equal_nan=False
        ):
            raise CheckpointCompatibilityError(
                f"Aligned static grid {key!r} coordinates do not exactly match the checkpoint."
            )


def _normalize_region_validity(
    validity: ArrayLike, batch_size: int, height: int, width: int
) -> NDArray[np.bool_]:
    array = np.asarray(validity)
    if array.shape == (batch_size, 1, height, width):
        array = array[:, 0]
    if array.shape != (batch_size, height, width):
        raise ValueError(
            f"Validity shape must be {(batch_size, height, width)}; received {array.shape}."
        )
    return array.astype(np.bool_, copy=False)


class GdexRegionAccumulator:
    """Pooled vector, speed, and circular-direction metrics for one region."""

    def __init__(self, wind_direction_min_speed: float = 0.5) -> None:
        if (
            isinstance(wind_direction_min_speed, bool)
            or not isinstance(wind_direction_min_speed, (int, float))
            or not math.isfinite(wind_direction_min_speed)
            or wind_direction_min_speed <= 0
        ):
            raise ValueError("wind_direction_min_speed must be finite and positive.")
        self.wind_direction_min_speed = float(wind_direction_min_speed)
        self.samples = 0
        self.cells = 0
        self.direction_cells = 0
        self._vector_squared_error = 0.0
        self._wind_speed_squared_error = 0.0
        self._wind_direction_squared_error_radians = 0.0

    def add(
        self,
        prediction: ArrayLike,
        target: ArrayLike,
        validity: ArrayLike,
    ) -> None:
        """Accumulate a batch of physical (u, v) predictions and GDEX truth."""

        predicted = np.asarray(prediction)
        truth = np.asarray(target)
        if predicted.ndim != 4 or predicted.shape[1] != 2 or truth.shape != predicted.shape:
            raise ValueError(
                "prediction and target must both have shape (batch, 2, height, width); "
                f"received {predicted.shape} and {truth.shape}."
            )
        batch_size, _, height, width = predicted.shape
        valid = _normalize_region_validity(validity, batch_size, height, width)
        predicted64 = predicted.astype(np.float64, copy=False)
        truth64 = truth.astype(np.float64, copy=False)
        valid = valid & np.isfinite(predicted64).all(axis=1) & np.isfinite(truth64).all(axis=1)
        self.samples += batch_size
        cell_count = int(valid.sum())
        if cell_count == 0:
            return

        error_u = predicted64[:, 0] - truth64[:, 0]
        error_v = predicted64[:, 1] - truth64[:, 1]
        vector_squared = error_u * error_u + error_v * error_v
        predicted_speed = np.hypot(predicted64[:, 0], predicted64[:, 1])
        truth_speed = np.hypot(truth64[:, 0], truth64[:, 1])
        speed_squared = np.square(predicted_speed - truth_speed)
        self.cells += cell_count
        self._vector_squared_error += float(vector_squared[valid].sum(dtype=np.float64))
        self._wind_speed_squared_error += float(speed_squared[valid].sum(dtype=np.float64))

        direction_valid = valid & (truth_speed >= self.wind_direction_min_speed)
        direction_count = int(direction_valid.sum())
        if direction_count:
            predicted_angle = np.arctan2(predicted64[:, 1], predicted64[:, 0])
            truth_angle = np.arctan2(truth64[:, 1], truth64[:, 0])
            angle_error = (
                np.remainder(predicted_angle - truth_angle + math.pi, 2.0 * math.pi) - math.pi
            )
            self.direction_cells += direction_count
            self._wind_direction_squared_error_radians += float(
                np.square(angle_error)[direction_valid].sum(dtype=np.float64)
            )

    def result(self) -> GdexRegionResult:
        """Return pooled metrics; undefined direction statistics are JSON null."""

        return {
            "samples": self.samples,
            "cells": self.cells,
            "direction_cells": self.direction_cells,
            "vector_rmse": (
                math.sqrt(self._vector_squared_error / self.cells) if self.cells else None
            ),
            "wind_speed_rmse": (
                math.sqrt(self._wind_speed_squared_error / self.cells) if self.cells else None
            ),
            "wind_direction_rmse_deg": (
                math.degrees(
                    math.sqrt(self._wind_direction_squared_error_radians / self.direction_cells)
                )
                if self.direction_cells
                else None
            ),
        }


def _normalize_batch_mask(
    mask: ArrayLike, batch_size: int, height: int, width: int
) -> NDArray[np.int8]:
    array = np.asarray(mask)
    if array.shape == (height, width):
        array = np.broadcast_to(array[None, :, :], (batch_size, height, width))
    elif array.shape == (batch_size, 1, height, width):
        array = array[:, 0]
    if array.shape != (batch_size, height, width):
        raise ValueError(
            "land_sea_mask must have shape (height, width) or "
            f"(batch, height, width); received {array.shape}."
        )
    return validate_land_sea_mask(array)


def _new_region_accumulators(min_speed: float) -> dict[str, GdexRegionAccumulator]:
    return {name: GdexRegionAccumulator(min_speed) for name in REGION_NAMES}


class GdexMetricsAccumulator:
    """Overall and monthly all/land/sea metrics under one shared mask contract."""

    def __init__(self, wind_direction_min_speed: float = 0.5) -> None:
        self.wind_direction_min_speed = float(wind_direction_min_speed)
        self.regions = _new_region_accumulators(self.wind_direction_min_speed)
        self.monthly: dict[str, dict[str, GdexRegionAccumulator]] = {}

    def add(
        self,
        prediction: ArrayLike,
        target: ArrayLike,
        land_sea_mask: ArrayLike,
        timestamps: ArrayLike,
        *,
        shared_validity: ArrayLike | None = None,
    ) -> None:
        """Accumulate with an optional common validity mask for paired models."""

        predicted = np.asarray(prediction)
        truth = np.asarray(target)
        if predicted.ndim != 4 or predicted.shape[1] != 2 or truth.shape != predicted.shape:
            raise ValueError(
                "prediction and target must both have shape (batch, 2, height, width); "
                f"received {predicted.shape} and {truth.shape}."
            )
        batch_size, _, height, width = predicted.shape
        mask = _normalize_batch_mask(land_sea_mask, batch_size, height, width)
        normalized_times = _normalize_time_array(timestamps, "sample timestamps")
        if normalized_times.size != batch_size:
            raise ValueError(
                f"Expected {batch_size} sample timestamps; received {normalized_times.size}."
            )
        common_validity = mask >= 0
        if shared_validity is not None:
            common_validity = common_validity & _normalize_region_validity(
                shared_validity, batch_size, height, width
            )
        validity = {
            "all": common_validity,
            "land": common_validity & (mask == 1),
            "sea": common_validity & (mask == 0),
        }
        for region, region_validity in validity.items():
            self.regions[region].add(predicted, truth, region_validity)

        months = [str(np.datetime_as_string(value, unit="M")) for value in normalized_times]
        for month in sorted(set(months)):
            selected = np.asarray([value == month for value in months], dtype=bool)
            accumulators = self.monthly.setdefault(
                month, _new_region_accumulators(self.wind_direction_min_speed)
            )
            for region in REGION_NAMES:
                accumulators[region].add(
                    predicted[selected],
                    truth[selected],
                    validity[region][selected],
                )

    def result(self) -> dict[str, Any]:
        """Return deterministic overall and monthly metrics and denominator counts."""

        overall: dict[str, GdexRegionResult] = {
            region: self.regions[region].result() for region in REGION_NAMES
        }
        return {
            "wind_direction_min_speed_mps": self.wind_direction_min_speed,
            "samples": overall["all"]["samples"],
            "metrics": overall,
            "monthly": {
                month: {
                    "samples": int(accumulators["all"].samples),
                    "metrics": {region: accumulators[region].result() for region in REGION_NAMES},
                }
                for month, accumulators in sorted(self.monthly.items())
            },
        }


def summarize_sample(
    prediction: ArrayLike,
    target: ArrayLike,
    land_sea_mask: ArrayLike,
    *,
    wind_direction_min_speed: float = 0.5,
) -> SampleTruthMetrics:
    """Compute one deterministic sample's D1 score and mean active truth speed."""

    predicted = np.asarray(prediction)[None, ...]
    truth = np.asarray(target)[None, ...]
    accumulator = GdexRegionAccumulator(wind_direction_min_speed)
    active = np.asarray(land_sea_mask) >= 0
    if active.ndim != 2 or active.shape != predicted.shape[-2:]:
        raise ValueError(
            f"land_sea_mask shape {active.shape} does not match sample grid {predicted.shape[-2:]}."
        )
    validated_mask = validate_land_sea_mask(land_sea_mask)
    active = validated_mask >= 0
    accumulator.add(predicted, truth, active[None, ...])
    result = accumulator.result()
    valid_cells = result["cells"]
    if valid_cells == 0:
        return SampleTruthMetrics(None, None, None, 0)
    valid = (
        (np.asarray(land_sea_mask) >= 0)
        & np.isfinite(np.asarray(prediction)).all(axis=0)
        & np.isfinite(np.asarray(target)).all(axis=0)
    )
    truth_speed = np.hypot(np.asarray(target)[0], np.asarray(target)[1])
    return SampleTruthMetrics(
        vector_rmse=float(cast(float, result["vector_rmse"])),
        wind_speed_rmse=float(cast(float, result["wind_speed_rmse"])),
        mean_truth_speed=float(truth_speed[valid].mean(dtype=np.float64)),
        valid_cells=valid_cells,
    )


def _validate_case_record(record: D1CaseRecord) -> None:
    if (
        isinstance(record.index, bool)
        or not isinstance(record.index, (int, np.integer))
        or record.index < 0
    ):
        raise ValueError("D1 case index must be a non-negative integer.")
    if not isinstance(record.timestamp, np.datetime64) or np.isnat(record.timestamp):
        raise ValueError("D1 case timestamp must be a valid datetime64.")
    for name, value in (
        ("vector_rmse", record.vector_rmse),
        ("mean_truth_speed", record.mean_truth_speed),
    ):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"D1 case {name} must be finite and non-negative.")


def select_d1_representative_cases(
    records: Sequence[D1CaseRecord],
) -> dict[str, D1CaseRecord | None]:
    """Select stable representative cases using only GDEX truth and D1 scores."""

    if not records:
        raise ValueError("Cannot select representative GDEX cases from an empty record list.")
    normalized: dict[np.datetime64, D1CaseRecord] = {}
    for record in records:
        _validate_case_record(record)
        timestamp = record.timestamp.astype("datetime64[ns]")
        if timestamp in normalized:
            raise ValueError(f"Duplicate D1 case timestamp: {_format_timestamp(timestamp)}.")
        normalized[timestamp] = D1CaseRecord(
            index=int(record.index),
            timestamp=timestamp,
            vector_rmse=float(record.vector_rmse),
            mean_truth_speed=float(record.mean_truth_speed),
        )
    ordered = [normalized[key] for key in sorted(normalized)]
    median_rmse = float(np.median([record.vector_rmse for record in ordered]))
    quartile_speed = float(
        np.quantile([record.mean_truth_speed for record in ordered], 0.75, method="linear")
    )
    high_wind = [record for record in ordered if record.mean_truth_speed >= quartile_speed]
    return {
        "typical": min(
            ordered, key=lambda record: (abs(record.vector_rmse - median_rmse), record.timestamp)
        ),
        "best": min(ordered, key=lambda record: (record.vector_rmse, record.timestamp)),
        "worst": min(ordered, key=lambda record: (-record.vector_rmse, record.timestamp)),
        "high_wind": min(high_wind, key=lambda record: (-record.vector_rmse, record.timestamp)),
    }


def _metric_change(reference: Any, comparison: Any) -> dict[str, float | None]:
    if reference is None or comparison is None:
        return {
            "deterministic": reference,
            "diffusion": comparison,
            "delta_diffusion_minus_deterministic": None,
            "percent_change": None,
        }
    reference_value = float(reference)
    comparison_value = float(comparison)
    delta = comparison_value - reference_value
    percent_change = 100.0 * delta / reference_value if reference_value != 0.0 else None
    return {
        "deterministic": reference_value,
        "diffusion": comparison_value,
        "delta_diffusion_minus_deterministic": delta,
        "percent_change": percent_change,
    }


def _compare_metric_block(
    deterministic: Mapping[str, Any], diffusion: Mapping[str, Any], scope: str
) -> dict[str, Any]:
    count_keys = ("samples", "cells", "direction_cells")
    for count_key in count_keys:
        if count_key not in deterministic or count_key not in diffusion:
            raise ValueError(f"Paired {scope} metrics are missing {count_key!r}.")
        if deterministic.get(count_key) != diffusion.get(count_key):
            raise ValueError(
                f"Paired {scope} metrics do not cover the same {count_key}: "
                f"{deterministic.get(count_key)!r} != {diffusion.get(count_key)!r}."
            )
    compared: dict[str, Any] = {
        "samples": deterministic["samples"],
        "cells": deterministic["cells"],
        "direction_cells": deterministic["direction_cells"],
    }
    for metric in PAIRED_METRIC_KEYS:
        compared[metric] = _metric_change(deterministic.get(metric), diffusion.get(metric))
    return compared


def compare_gdex_paired_metrics(
    deterministic: Mapping[str, Any], diffusion: Mapping[str, Any]
) -> dict[str, Any]:
    """Compute paired diffusion-minus-D1 deltas after exact denominator reconciliation."""

    det_metrics = deterministic.get("metrics")
    diff_metrics = diffusion.get("metrics")
    if not isinstance(det_metrics, Mapping) or not isinstance(diff_metrics, Mapping):
        raise ValueError("Both metric payloads must contain a metrics mapping.")
    compared_regions: dict[str, Any] = {}
    for region in REGION_NAMES:
        if region not in det_metrics or region not in diff_metrics:
            raise ValueError(f"Both metric payloads must contain region {region!r}.")
        compared_regions[region] = _compare_metric_block(
            det_metrics[region], diff_metrics[region], f"overall {region}"
        )

    det_monthly = deterministic.get("monthly")
    diff_monthly = diffusion.get("monthly")
    if not isinstance(det_monthly, Mapping) or not isinstance(diff_monthly, Mapping):
        raise ValueError("Both metric payloads must contain a monthly mapping.")
    if set(det_monthly) != set(diff_monthly):
        raise ValueError(
            "Paired monthly metrics have different month sets: "
            f"{sorted(det_monthly)} != {sorted(diff_monthly)}."
        )
    compared_months: dict[str, Any] = {}
    for month in sorted(det_monthly):
        det_month = det_monthly[month]
        diff_month = diff_monthly[month]
        if not isinstance(det_month, Mapping) or not isinstance(diff_month, Mapping):
            raise ValueError(f"Monthly metric entry {month!r} must be a mapping.")
        det_month_metrics = det_month.get("metrics")
        diff_month_metrics = diff_month.get("metrics")
        if not isinstance(det_month_metrics, Mapping) or not isinstance(
            diff_month_metrics, Mapping
        ):
            raise ValueError(f"Monthly metric entry {month!r} is missing region metrics.")
        month_regions: dict[str, Any] = {}
        for region in REGION_NAMES:
            month_regions[region] = _compare_metric_block(
                det_month_metrics[region],
                diff_month_metrics[region],
                f"monthly {month} {region}",
            )
        compared_months[month] = month_regions
    return {
        "paired_samples": int(compared_regions["all"]["samples"]),
        "regions": compared_regions,
        "monthly": compared_months,
    }


def case_record_to_dict(record: D1CaseRecord | None) -> dict[str, Any] | None:
    """Serialize one selected case with a portable UTC timestamp."""

    if record is None:
        return None
    return {
        "index": record.index,
        "timestamp": _format_timestamp(record.timestamp),
        "vector_rmse": record.vector_rmse,
        "mean_truth_speed": record.mean_truth_speed,
    }
