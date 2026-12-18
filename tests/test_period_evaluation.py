from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from uvdownscaler.checkpoint import save_checkpoint_bundle
from uvdownscaler.config import ProjectConfig
from uvdownscaler.data import (
    NetCDFCatalog,
    UVDownscalerDataset,
    compute_training_statistics,
)
from uvdownscaler.errors import DataValidationError
from uvdownscaler.evaluation import evaluate_period_with_sample_records
from uvdownscaler.models.deterministic import DeterministicUNet


def test_times_between_crosses_splits_and_is_half_open(
    project_config: ProjectConfig,
) -> None:
    catalog = NetCDFCatalog(project_config)

    assert catalog.times_between("2023-01-01T01:00:00", "2024-01-01T03:00:00") == [
        np.datetime64("2023-01-01T01:00:00"),
        np.datetime64("2023-01-01T02:00:00"),
        np.datetime64("2023-01-01T03:00:00"),
        np.datetime64("2024-01-01T02:00:00"),
    ]
    assert catalog.times_between("2023-01-01T00:00:00", "2024-01-01T02:00:00") == [
        np.datetime64("2023-01-01T00:00:00"),
        np.datetime64("2023-01-01T01:00:00"),
        np.datetime64("2023-01-01T02:00:00"),
        np.datetime64("2023-01-01T03:00:00"),
    ]


@pytest.mark.parametrize(
    ("start", "end", "message"),
    [
        ("2024-01-02", "2024-01-01", "start must be earlier than end"),
        ("2023-01-01T00:00:00Z", "2024-01-01", "timezone-naive"),
        ("2020-01-01", "2020-02-01", "No complete target samples"),
    ],
)
def test_times_between_rejects_invalid_bounds(
    project_config: ProjectConfig, start: str, end: str, message: str
) -> None:
    catalog = NetCDFCatalog(project_config)
    with pytest.raises((ValueError, DataValidationError), match=message):
        catalog.times_between(start, end)


def test_dataset_accepts_validated_explicit_period_times(
    project_config: ProjectConfig,
) -> None:
    catalog = NetCDFCatalog(project_config)
    times = [
        np.datetime64("2023-01-01T03:00:00"),
        np.datetime64("2024-01-01T02:00:00"),
    ]
    dataset = UVDownscalerDataset(catalog, "period", times=times)

    assert dataset.split == "period"
    assert dataset.times == times
    assert len(dataset) == 2

    with pytest.raises(DataValidationError, match="strictly increasing"):
        UVDownscalerDataset(catalog, "period", times=[times[1], times[0]])
    with pytest.raises(DataValidationError, match="not complete configured samples"):
        UVDownscalerDataset(catalog, "period", times=[np.datetime64("2023-01-01T02:30:00")])


def test_evaluate_period_returns_cross_split_monthly_metrics_and_records(
    project_config: ProjectConfig, tmp_path: Path
) -> None:
    catalog = NetCDFCatalog(project_config)
    statistics = compute_training_statistics(catalog)
    checkpoint = save_checkpoint_bundle(
        tmp_path / "deterministic.ckpt",
        stage="deterministic",
        model=DeterministicUNet(
            base_channels=project_config.model.base_channels,
            depth=project_config.model.depth,
            time_embedding_dim=project_config.model.time_embedding_dim,
        ),
        config=project_config,
        statistics=statistics,
        latitude=catalog.high_lat,
        longitude=catalog.high_lon,
    )

    result, records = evaluate_period_with_sample_records(
        project_config,
        checkpoint=str(checkpoint),
        start="2023-01-01T01:00:00",
        end="2024-01-01T03:00:00",
        device_request="cpu",
    )

    assert result["stage"] == "deterministic"
    assert result["split"] == "period"
    assert result["samples"] == 4
    assert result["period"] == {
        "start": "2023-01-01T01:00:00",
        "end": "2024-01-01T03:00:00",
        "end_exclusive": True,
    }
    assert set(result["metrics"]) == {"all", "land", "sea"}
    assert result["monthly"]["2023-01"]["samples"] == 3
    assert result["monthly"]["2024-01"]["samples"] == 1
    assert [record["index"] for record in records] == [0, 1, 2, 3]
    assert [record["timestamp"] for record in records] == [
        "2023-01-01T01:00:00",
        "2023-01-01T02:00:00",
        "2023-01-01T03:00:00",
        "2024-01-01T02:00:00",
    ]
    assert all(np.isfinite(record["model_rmse"]) for record in records)
    assert all(np.isfinite(record["baseline_rmse"]) for record in records)
