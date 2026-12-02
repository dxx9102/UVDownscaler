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
    assert accumulator.result(ensemble=False)["wind_direction_rmse_deg"] == pytest.approx(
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
    assert all_scores.result(False)["wind_direction_rmse_deg"] == pytest.approx(
        math.sqrt((10.0**2 + 90.0**2) / 2.0)
    )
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
    assert result["wind_direction_rmse_deg"] is None


def test_component_metrics_use_component_count_and_speed_uses_cell_count() -> None:
    prediction = torch.tensor([[[[3.0]], [[4.0]]]])
    target = torch.tensor([[[[0.0]], [[1.0]]]])
    accumulator = _RegionAccumulator()
    accumulator.add_deterministic(
        prediction,
        target,
        torch.ones(1, 1, 1, 1),
        wind_direction_min_speed=0.5,
    )

    result = accumulator.result(ensemble=False)
    assert result["rmse"] == pytest.approx(3.0)
    assert result["mae"] == pytest.approx(3.0)
    assert result["bias"] == pytest.approx(3.0)
    assert result["wind_speed_rmse"] == pytest.approx(4.0)
    expected_direction = math.degrees(math.atan2(4, 3) - math.pi / 2)
    assert result["wind_direction_mae_deg"] == pytest.approx(abs(expected_direction))
    assert result["wind_direction_rmse_deg"] == pytest.approx(abs(expected_direction))


def test_metrics_accumulate_across_batches_and_land_sea_masks() -> None:
    prediction = torch.tensor([[[[2.0, 4.0]], [[0.0, 0.0]]]])
    target = torch.zeros_like(prediction)
    land = torch.tensor([[[[1.0, 0.0]]]])
    sea = 1.0 - land
    land_scores = _RegionAccumulator()
    sea_scores = _RegionAccumulator()
    for validity in (land, sea):
        accumulator = land_scores if validity is land else sea_scores
        accumulator.add_deterministic(
            prediction,
            target,
            validity,
            wind_direction_min_speed=0.5,
        )
    # A second, different batch must contribute to the same component/cell denominators.
    second_prediction = torch.tensor([[[[4.0, 8.0]], [[0.0, 0.0]]]])
    land_scores.add_deterministic(second_prediction, target, land, wind_direction_min_speed=0.5)
    assert land_scores.result(False)["rmse"] == pytest.approx(math.sqrt(5.0))
    assert land_scores.result(False)["wind_speed_rmse"] == pytest.approx(math.sqrt(10.0))
    assert sea_scores.result(False)["rmse"] == pytest.approx(math.sqrt(8.0))


def test_crps_uses_component_count_without_extra_factor() -> None:
    members = torch.tensor(
        [
            [[[[1.0]], [[1.0]]]],
            [[[[3.0]], [[3.0]]]],
        ]
    )
    target = torch.zeros(1, 2, 1, 1)
    validity = torch.ones(1, 1, 1, 1)
    accumulator = _RegionAccumulator()
    accumulator.add_deterministic(target, target, validity, wind_direction_min_speed=0.5)
    accumulator.add_ensemble(members, target, validity, target)

    assert accumulator.result(ensemble=True)["crps"] == pytest.approx(1.0)
