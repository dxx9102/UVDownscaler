from __future__ import annotations

import numpy as np
import pytest

from uvdownscaler.interpolation import conservative_bilinear_interpolate


def test_descending_latitude_interior_and_boundary_extension() -> None:
    source_lat = np.array([3.0, 2.0, 1.0, 0.0])
    source_lon = np.array([0.0, 1.0, 2.0, 3.0])
    field = source_lat[:, None] * 10.0 + source_lon[None, :]
    target_lat = np.array([3.25, 2.5, 2.0, -0.25])
    target_lon = np.array([-0.25, 0.0, 0.5, 1.0, 3.25])
    result = conservative_bilinear_interpolate(
        field, source_lat, source_lon, target_lat, target_lon
    )
    expected = np.clip(target_lat, 0, 3)[:, None] * 10.0 + np.clip(target_lon, 0, 3)[None, :]
    np.testing.assert_allclose(result, expected, atol=1e-6)


def test_rejects_nonfinite_source_and_duplicate_coordinates() -> None:
    field = np.ones((3, 3), dtype=np.float32)
    field[1, 1] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        conservative_bilinear_interpolate(field, [2, 1, 0], [0, 1, 2], [1], [1])
    with pytest.raises(ValueError, match="unique"):
        conservative_bilinear_interpolate(np.ones((3, 3)), [2, 1, 1], [0, 1, 2], [1], [1])
