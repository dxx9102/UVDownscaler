from __future__ import annotations

import math

import pytest
import torch

from uvdownscaler.evaluation import _RegionAccumulator


def _vector(angle_degrees: float, speed: float) -> list[float]:
    radians = math.radians(angle_degrees)
    return [speed * math.cos(radians), speed * math.sin(radians)]


def test_wind_direction_error_wraps_across_north() -> None:
    prediction = torch.tensor(_vector(0.0, 1.0)).view(1, 2, 1, 1)
    target = torch.tensor(_vector(359.0, 1.0)).view(1, 2, 1, 1)
    accumulator = _RegionAccumulator()
    accumulator.add_deterministic(
        prediction,
        target,
        torch.ones(1, 1, 1, 1),
        wind_direction_min_speed=0.5,
    )
    assert accumulator.result(ensemble=False)["wind_direction_mae_deg"] == pytest.approx(
        1.0, abs=2e-5
    )


def test_wind_direction_threshold_and_region_statistics() -> None:
    prediction = torch.tensor(
        [
            _vector(10.0, 1.0),
            _vector(0.0, 0.1),
            _vector(-90.0, 1.0),
            _vector(0.0, 1.0),
        ]
    ).T.reshape(1, 2, 1, 4)
    target = torch.tensor(
        [
            _vector(0.0, 1.0),
            _vector(0.0, 1.0),
            _vector(0.0, 1.0),
            _vector(0.0, 0.2),
        ]
    ).T.reshape(1, 2, 1, 4)
    mask = torch.tensor([1.0, 1.0, 0.0, 0.0]).view(1, 1, 1, 4)

    all_scores = _RegionAccumulator()
    land_scores = _RegionAccumulator()
    sea_scores = _RegionAccumulator()
    for accumulator, validity in (
        (all_scores, torch.ones_like(mask)),
        (land_scores, mask),
        (sea_scores, 1.0 - mask),
    ):
        accumulator.add_deterministic(
            prediction,
            target,
            validity,
            wind_direction_min_speed=0.5,
        )

    assert all_scores.result(False)["wind_direction_mae_deg"] == pytest.approx(50.0)
    assert land_scores.result(False)["wind_direction_mae_deg"] == pytest.approx(10.0)
    assert sea_scores.result(False)["wind_direction_mae_deg"] == pytest.approx(90.0)


def test_wind_direction_without_valid_cells_is_undefined() -> None:
    prediction = torch.tensor(_vector(0.0, 0.1)).view(1, 2, 1, 1)
    target = torch.tensor(_vector(90.0, 0.1)).view(1, 2, 1, 1)
    accumulator = _RegionAccumulator()
    accumulator.add_deterministic(
        prediction,
        target,
        torch.ones(1, 1, 1, 1),
        wind_direction_min_speed=0.5,
    )
    result = accumulator.result(ensemble=False)
    assert result["wind_direction_mae_deg"] is None
