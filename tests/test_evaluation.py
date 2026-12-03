from __future__ import annotations

import math
from typing import ClassVar

import numpy as np
import pytest
import torch

import uvdownscaler.evaluation as evaluation
from uvdownscaler.config import ProjectConfig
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

    assert all_scores.result(False)["wind_direction_mae_deg"] == pytest.approx(100.0 / 3.0)
    assert all_scores.result(False)["wind_direction_rmse_deg"] == pytest.approx(
        math.sqrt((10.0**2 + 90.0**2) / 3.0)
    )
    assert land_scores.result(False)["wind_direction_mae_deg"] == pytest.approx(5.0)
    assert land_scores.result(False)["wind_direction_rmse_deg"] == pytest.approx(math.sqrt(50.0))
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


def test_wind_direction_counts_low_prediction_speed_when_truth_speed_is_valid() -> None:
    prediction = torch.tensor(_vector(90.0, 0.1)).view(1, 2, 1, 1)
    target = torch.tensor(_vector(0.0, 2.0)).view(1, 2, 1, 1)
    accumulator = _RegionAccumulator()
    accumulator.add_deterministic(
        prediction,
        target,
        torch.ones(1, 1, 1, 1),
        wind_direction_min_speed=0.5,
    )
    assert accumulator.result(False)["wind_direction_mae_deg"] == pytest.approx(90.0)
    assert accumulator.result(False)["wind_direction_rmse_deg"] == pytest.approx(90.0)


def test_vector_rmse_and_component_metrics_use_their_correct_denominators() -> None:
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
    assert result["vector_rmse"] == pytest.approx(math.sqrt(18.0))
    assert result["mae"] == pytest.approx(3.0)
    assert result["u_bias"] == pytest.approx(3.0)
    assert result["v_bias"] == pytest.approx(3.0)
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
    assert land_scores.result(False)["vector_rmse"] == pytest.approx(math.sqrt(10.0))
    assert land_scores.result(False)["wind_speed_rmse"] == pytest.approx(math.sqrt(10.0))
    assert sea_scores.result(False)["vector_rmse"] == pytest.approx(4.0)


def test_component_biases_do_not_cancel() -> None:
    prediction = torch.tensor([[[[2.0]], [[-2.0]]]])
    target = torch.zeros_like(prediction)
    accumulator = _RegionAccumulator()
    accumulator.add_deterministic(
        prediction, target, torch.ones(1, 1, 1, 1), wind_direction_min_speed=0.0
    )
    result = accumulator.result(False)
    assert result["u_bias"] == pytest.approx(2.0)
    assert result["v_bias"] == pytest.approx(-2.0)
    assert "bias" not in result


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

    result = accumulator.result(ensemble=True)
    assert result["fair_crps"] == pytest.approx(1.0)
    assert "crps" not in result


def test_spread_uses_vector_magnitude_and_zero_skill_is_undefined() -> None:
    members = torch.tensor(
        [
            [[[[1.0]], [[1.0]]]],
            [[[[3.0]], [[3.0]]]],
        ]
    )
    target = torch.zeros(1, 2, 1, 1)
    accumulator = _RegionAccumulator()
    accumulator.add_deterministic(target, target, torch.ones(1, 1, 1, 1), 0.0)
    accumulator.add_ensemble(members, target, torch.ones(1, 1, 1, 1), target)
    result = accumulator.result(True)
    assert result["spread"] == pytest.approx(math.sqrt(2.0))
    assert result["spread_skill"] is None
    assert result["spread_skill_correlation"] is None


def test_spread_skill_correlation_is_undefined_for_one_sample_or_zero_variance() -> None:
    members = torch.tensor(
        [
            [[[[0.0]], [[0.0]]]],
            [[[[2.0]], [[2.0]]]],
        ]
    )
    target = torch.zeros(1, 2, 1, 1)
    validity = torch.ones(1, 1, 1, 1)
    one_sample = _RegionAccumulator()
    one_sample.add_deterministic(target, target, validity, 0.0)
    one_sample.add_ensemble(members, target, validity, target)
    assert one_sample.result(True)["spread_skill_correlation"] is None

    constant = _RegionAccumulator()
    nonzero_prediction = torch.ones_like(target)
    for _ in range(2):
        constant.add_deterministic(nonzero_prediction, target, validity, 0.0)
        constant.add_ensemble(members, target, validity, nonzero_prediction)
    assert constant.result(True)["spread_skill_correlation"] is None


def test_spread_skill_correlation_is_one_for_increasing_paired_values() -> None:
    target = torch.zeros(1, 2, 1, 1)
    validity = torch.ones(1, 1, 1, 1)
    accumulator = _RegionAccumulator()
    for member_upper, skill in ((2e-4, 1000.0), (4e-4, 2000.0)):
        members = torch.tensor(
            [
                [[[[0.0]], [[0.0]]]],
                [[[[member_upper]], [[0.0]]]],
            ]
        )
        prediction = torch.tensor([[[[skill]], [[0.0]]]])
        accumulator.add_deterministic(prediction, target, validity, 0.0)
        accumulator.add_ensemble(members, target, validity, prediction)

    assert accumulator.result(True)["spread_skill_correlation"] == pytest.approx(1.0)


def test_evaluate_split_monthly_baseline_and_diffusion_accumulation(
    project_config: ProjectConfig, monkeypatch
) -> None:
    times = [
        "2024-01-15T00:00",
        "2024-01-31T00:00",
        "2024-02-01T00:00",
        "2025-01-01T00:00",
    ]
    baseline_u = torch.tensor([1.0, 3.0, 5.0, 7.0])
    prediction_u = baseline_u + 1.0
    deltas = torch.tensor([0.5, 1.0, 1.5, 2.0])
    masks = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]])

    class SyntheticCatalog:
        shape = (1, 2)
        high_lat = torch.tensor([50.0]).numpy()
        high_lon = torch.tensor([10.0, 11.0]).numpy()

        def __init__(self, config):
            del config

        def times_for_split(self, split):
            assert split == "val"
            return [np.datetime64(value, "m") for value in times]

    class SyntheticDataset:
        def __init__(self, catalog, split, statistics):
            del statistics
            self.times = catalog.times_for_split(split)
            self._files = None

        def __len__(self):
            return len(self.times)

        def __getitem__(self, index):
            return {
                "mask": masks[index].view(1, 1, 2),
                "raw_target": torch.zeros(2, 1, 2),
                "raw_baseline": torch.tensor(
                    [[[baseline_u[index], baseline_u[index]]], [[0.0, 0.0]]]
                ),
                "prediction": torch.tensor(
                    [[[prediction_u[index], prediction_u[index]]], [[0.0, 0.0]]]
                ),
                "delta": deltas[index],
            }

    class SyntheticLoader:
        def __init__(self, dataset, batch_size, shuffle, num_workers):
            del shuffle, num_workers
            self.dataset = dataset
            self.batch_size = batch_size

        def __iter__(self):
            for start in range(0, len(self.dataset), self.batch_size):
                values = [
                    self.dataset[index]
                    for index in range(start, min(start + self.batch_size, len(self.dataset)))
                ]
                yield {key: torch.stack([item[key] for item in values]) for key in values[0]}

    seed_calls = []

    class SyntheticInference:
        seed = 100
        members = 2
        payload: ClassVar[dict[str, object]] = {
            "grid": {
                "shape": [1, 2],
                "latitude": torch.tensor([50.0]),
                "longitude": torch.tensor([10.0, 11.0]),
            }
        }
        statistics = None

        def __init__(self, stage, checkpoint, device, diffusion_values, config):
            del stage, checkpoint, device, diffusion_values, config

        def diffusion_ensemble(self, batch, *, seed):
            seed_calls.append(seed)
            prediction = batch["prediction"]
            delta = batch["delta"].view(1, -1, 1, 1, 1)
            members = torch.cat(
                (prediction.unsqueeze(0) - delta, prediction.unsqueeze(0) + delta), dim=0
            )
            return members, prediction

    config = project_config
    config.diffusion.sampler_steps = 2
    config.diffusion.ensemble_members = 2
    config.diffusion.member_chunk_size = 1
    config.diffusion.seed = 100
    monkeypatch.setattr(evaluation, "NetCDFCatalog", SyntheticCatalog)
    monkeypatch.setattr(evaluation, "UVDownscalerDataset", SyntheticDataset)
    monkeypatch.setattr(evaluation, "WindInference", SyntheticInference)
    monkeypatch.setattr(evaluation, "DataLoader", SyntheticLoader)
    monkeypatch.setattr(evaluation, "inference_loader_batch_size", lambda config, stage: 3)

    result = evaluation.evaluate_split(
        config, stage="diffusion", checkpoint="unused", split="val", device_request="cpu"
    )

    assert seed_calls == [100, 101]
    assert list(result["monthly"]) == ["2024-01", "2024-02", "2025-01"]
    assert [result["monthly"][month]["samples"] for month in result["monthly"]] == [2, 1, 1]
    assert result["baseline_metrics"]["all"]["vector_rmse"] == pytest.approx(math.sqrt(21.0))
    assert result["monthly"]["2024-01"]["baseline_metrics"]["all"]["vector_rmse"] == pytest.approx(
        math.sqrt(5.0)
    )
    assert result["baseline_metrics"]["land"]["vector_rmse"] == pytest.approx(math.sqrt(15.0))
    assert result["baseline_metrics"]["sea"]["vector_rmse"] == pytest.approx(math.sqrt(27.0))
    assert result["monthly"]["2024-02"]["baseline_metrics"]["sea"] == {}
    assert result["monthly"]["2025-01"]["baseline_metrics"]["land"] == {}
    assert result["metrics"]["all"]["vector_rmse"] == pytest.approx(math.sqrt(30.0))
    assert result["metrics"]["land"]["vector_rmse"] == pytest.approx(math.sqrt(23.0))
    assert result["metrics"]["sea"]["vector_rmse"] == pytest.approx(math.sqrt(37.0))
    assert result["monthly"]["2024-01"]["metrics"]["all"]["vector_rmse"] == pytest.approx(
        math.sqrt(10.0)
    )
    assert result["monthly"]["2024-02"]["metrics"]["land"]["vector_rmse"] == pytest.approx(6.0)
    assert result["monthly"]["2024-02"]["metrics"]["sea"] == {}
    assert result["metrics"]["all"]["wind_direction_mae_deg"] is None
    assert result["monthly"]["2024-02"]["metrics"]["all"]["wind_direction_mae_deg"] is None
    assert result["metrics"]["all"]["fair_crps"] == pytest.approx(1.875)
    assert result["monthly"]["2024-01"]["metrics"]["all"]["fair_crps"] == pytest.approx(1.125)
    assert result["monthly"]["2024-02"]["metrics"]["all"]["spread"] == pytest.approx(
        math.sqrt(2.0) * 1.5
    )
    assert result["monthly"]["2025-01"]["metrics"]["all"]["spread_skill"] == pytest.approx(
        math.sqrt(2.0) / 4.0
    )
    assert result["metrics"]["all"]["spread_skill_correlation"] == pytest.approx(1.0)
    assert result["monthly"]["2024-01"]["metrics"]["all"][
        "spread_skill_correlation"
    ] == pytest.approx(1.0)
    assert "fair_crps" not in result["baseline_metrics"]["all"]

    limited = evaluation.evaluate_split(
        config, stage="diffusion", checkpoint="unused", split="val", device_request="cpu", limit=3
    )
    assert list(limited["monthly"]) == ["2024-01", "2024-02"]
    assert limited["samples"] == 3
