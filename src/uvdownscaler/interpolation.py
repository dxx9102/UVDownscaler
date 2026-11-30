"""Conservative bilinear interpolation with nearest edge extension."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _ascending(
    values: NDArray[np.floating], name: str
) -> tuple[NDArray[np.floating], NDArray[np.intp]]:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or values.size < 2:
        raise ValueError(
            f"{name} coordinates must be a one-dimensional array with at least two values."
        )
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} coordinates contain non-finite values.")
    order = np.argsort(values)
    sorted_values = values[order]
    if np.any(np.diff(sorted_values) <= 0):
        raise ValueError(f"{name} coordinates must be unique.")
    return sorted_values, order


def conservative_bilinear_interpolate(
    field: ArrayLike,
    source_lat: ArrayLike,
    source_lon: ArrayLike,
    target_lat: ArrayLike,
    target_lon: ArrayLike,
) -> NDArray[np.float32]:
    """Bilinearly interpolate ``field`` without extrapolating outside the source grid.

    Target points outside the source domain snap to the closest source coordinate.
    This implements the required narrow boundary strip behavior while leaving all
    interior points bilinear. Source latitude may be ascending or descending.
    """

    array = np.asarray(field, dtype=np.float64)
    lat, lat_order = _ascending(np.asarray(source_lat), "source_lat")
    lon, lon_order = _ascending(np.asarray(source_lon), "source_lon")
    if array.shape != (len(lat), len(lon)):
        raise ValueError(
            f"Field shape {array.shape} does not match source grid ({len(lat)}, {len(lon)})."
        )
    if not np.all(np.isfinite(array)):
        raise ValueError("Cannot interpolate a field containing non-finite values.")

    target_lat_array = np.asarray(target_lat, dtype=np.float64)
    target_lon_array = np.asarray(target_lon, dtype=np.float64)
    if target_lat_array.ndim != 1 or target_lon_array.ndim != 1:
        raise ValueError("Target coordinates must be one-dimensional.")
    if not np.all(np.isfinite(target_lat_array)) or not np.all(np.isfinite(target_lon_array)):
        raise ValueError("Target coordinates contain non-finite values.")

    # Sorting first handles descending latitude and gives deterministic argmin behavior.
    sorted_field = array[np.ix_(lat_order, lon_order)]
    lat_indices = np.searchsorted(lat, target_lat_array, side="right").clip(1, len(lat) - 1)
    lon_indices = np.searchsorted(lon, target_lon_array, side="right").clip(1, len(lon) - 1)
    lat_hi_index = lat_indices
    lat_lo_index = lat_indices - 1
    lon_hi_index = lon_indices
    lon_lo_index = lon_indices - 1

    lat_span = lat[lat_hi_index] - lat[lat_lo_index]
    lon_span = lon[lon_hi_index] - lon[lon_lo_index]
    weight_lat = ((target_lat_array - lat[lat_lo_index]) / lat_span).clip(0.0, 1.0)
    weight_lon = ((target_lon_array - lon[lon_lo_index]) / lon_span).clip(0.0, 1.0)

    # Broadcasting produces a target latitude by target longitude result.
    lower = sorted_field[np.ix_(lat_lo_index, lon_lo_index)]
    upper_lat = sorted_field[np.ix_(lat_hi_index, lon_lo_index)]
    upper_lon = sorted_field[np.ix_(lat_lo_index, lon_hi_index)]
    upper_both = sorted_field[np.ix_(lat_hi_index, lon_hi_index)]
    wl = weight_lat[:, None]
    wo = weight_lon[None, :]
    result = (
        lower * (1.0 - wl) * (1.0 - wo)
        + upper_lat * wl * (1.0 - wo)
        + upper_lon * (1.0 - wl) * wo
        + upper_both * wl * wo
    )
    return result.astype(np.float32, copy=False)
