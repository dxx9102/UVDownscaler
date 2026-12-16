from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import uvdownscaler.visualization as visualization
from uvdownscaler.visualization import (
    _GridSums,
    _plot_case,
    _plot_case_residual,
    _plot_grid_error_comparison,
    _plot_grid_residuals,
    _plot_overall_comparison,
    _plot_summary,
    select_representative_cases,
)


def test_representative_cases_are_deterministic_unique_and_degradation_optional() -> None:
    records = [
        {
            "index": 0,
            "model_rmse": 2.0,
            "baseline_rmse": 3.0,
            "sea_high_wind_cells": 0,
            "sea_high_wind_rmse": float("nan"),
        },
        {
            "index": 1,
            "model_rmse": 2.5,
            "baseline_rmse": 2.0,
            "sea_high_wind_cells": 20,
            "sea_high_wind_rmse": 4.0,
        },
        {
            "index": 2,
            "model_rmse": 3.0,
            "baseline_rmse": 2.0,
            "sea_high_wind_cells": 10,
            "sea_high_wind_rmse": 5.0,
        },
        {
            "index": 3,
            "model_rmse": 3.1,
            "baseline_rmse": 2.0,
            "sea_high_wind_cells": 0,
            "sea_high_wind_rmse": float("nan"),
        },
    ]

    selected = select_representative_cases(records)

    assert selected["typical"]["index"] == 1
    assert selected["sea_high_wind"]["index"] == 2
    assert selected["best_improvement"]["index"] == 0
    assert selected["model_degradation"]["index"] == 3
    assert len({record["index"] for record in selected.values() if record is not None}) == 4


def test_degradation_case_is_null_when_model_never_regresses() -> None:
    records = [
        {
            "index": 0,
            "model_rmse": 1.0,
            "baseline_rmse": 2.0,
            "sea_high_wind_cells": 0,
            "sea_high_wind_rmse": float("nan"),
        },
        {
            "index": 1,
            "model_rmse": 1.5,
            "baseline_rmse": 2.0,
            "sea_high_wind_cells": 0,
            "sea_high_wind_rmse": float("nan"),
        },
    ]
    assert select_representative_cases(records)["model_degradation"] is None


def test_grid_sums_compute_physical_vector_rmse_and_diffusion_residual() -> None:
    accumulator = _GridSums((1, 2))
    target = np.zeros((2, 1, 2), dtype=np.float32)
    prediction = np.asarray([[[1.0, 0.0]], [[0.0, 2.0]]], dtype=np.float32)
    baseline = np.asarray([[[2.0, 0.0]], [[0.0, 1.0]]], dtype=np.float32)
    accumulator.add(prediction, baseline, target)

    result = accumulator.arrays()
    np.testing.assert_allclose(result["model_vector_rmse_mps"], [[1.0, 2.0]])
    np.testing.assert_allclose(result["baseline_vector_rmse_mps"], [[2.0, 1.0]])
    np.testing.assert_allclose(result["diffusion_residual_u_mean_mps"], [[-1.0, 0.0]])
    np.testing.assert_allclose(result["diffusion_residual_v_mean_mps"], [[0.0, -2.0]])
    np.testing.assert_array_equal(result["valid_sample_count"], [[1, 1]])


def test_plots_write_png_and_pdf(tmp_path) -> None:
    metrics = {
        "metrics": {
            region: {"vector_rmse": 1.0, "wind_speed_rmse": 0.5}
            for region in ("all", "land", "sea")
        },
        "baseline_metrics": {
            region: {"vector_rmse": 2.0, "wind_speed_rmse": 1.0}
            for region in ("all", "land", "sea")
        },
        "speed_bins": {
            "speed_0_3": {
                "metrics": {
                    region: {"vector_rmse": 1.0, "wind_speed_rmse": 0.5}
                    for region in ("all", "land", "sea")
                },
                "baseline_metrics": {
                    region: {"vector_rmse": 2.0, "wind_speed_rmse": 1.0}
                    for region in ("all", "land", "sea")
                },
                "cell_fractions": {region: 1.0 for region in ("all", "land", "sea")},
            }
        },
        "monthly": {
            "2024-01": {
                "metrics": {region: {"vector_rmse": 1.0} for region in ("all", "land", "sea")},
                "baseline_metrics": {
                    region: {"vector_rmse": 2.0} for region in ("all", "land", "sea")
                },
            }
        },
    }
    _plot_summary(metrics, tmp_path, tmp_path / "deterministic_test.json")
    _plot_overall_comparison(metrics, tmp_path)
    assert (tmp_path / "deterministic_summary.png").is_file()
    assert (tmp_path / "deterministic_summary.pdf").is_file()
    assert (tmp_path / "overall_region_comparison.png").is_file()
    assert (tmp_path / "overall_region_comparison.pdf").is_file()

    fields = {
        "prediction": np.zeros((2, 2, 3)),
        "baseline": np.ones((2, 2, 3)),
        "target": np.ones((2, 2, 3)) * 2,
        "land": np.asarray([[True, True, False], [False, True, False]]),
    }
    record = {"timestamp": "2024-01-01", "model_rmse": 2.0, "baseline_rmse": 1.0}
    _plot_case(
        "typical",
        record,
        fields,
        np.asarray([2.0, 1.0]),
        np.asarray([100.0, 101.0, 102.0]),
        tmp_path,
    )
    assert (tmp_path / "case_typical.png").is_file()
    assert (tmp_path / "case_typical.pdf").is_file()
    _plot_case_residual(
        "typical",
        fields["target"],
        fields["prediction"],
        np.asarray([2.0, 1.0]),
        np.asarray([100.0, 101.0, 102.0]),
        tmp_path,
    )
    assert (tmp_path / "case_typical_residual.png").is_file()
    assert (tmp_path / "case_typical_residual.pdf").is_file()

    grid = _GridSums((2, 3))
    grid.add(fields["prediction"], fields["baseline"], fields["target"])
    grid_arrays = grid.arrays()
    _plot_grid_error_comparison(
        grid_arrays, np.asarray([2.0, 1.0]), np.asarray([100.0, 101.0, 102.0]), tmp_path
    )
    _plot_grid_residuals(
        grid_arrays, np.asarray([2.0, 1.0]), np.asarray([100.0, 101.0, 102.0]), tmp_path
    )
    assert (tmp_path / "grid_error_comparison.png").is_file()
    assert (tmp_path / "grid_error_comparison.pdf").is_file()
    assert (tmp_path / "diffusion_residual_grid.png").is_file()
    assert (tmp_path / "diffusion_residual_grid.pdf").is_file()


def test_empty_grid_accumulation_fails() -> None:
    with pytest.raises(ValueError, match="No samples were accumulated"):
        _GridSums((2, 2)).arrays()


def test_visualize_pipeline_writes_scope_comparison_and_coordinate_arrays(
    tmp_path, monkeypatch
) -> None:
    checkpoint = tmp_path / "model.ckpt"
    checkpoint.touch()
    metrics_path = tmp_path / "deterministic_test.json"
    metrics = {
        "stage": "deterministic",
        "split": "test",
        "checkpoint": str(checkpoint.resolve()),
        "samples": 2,
        "metrics": {
            region: {"vector_rmse": 1.0, "wind_speed_rmse": 0.5}
            for region in ("all", "land", "sea")
        },
        "baseline_metrics": {
            region: {"vector_rmse": 2.0, "wind_speed_rmse": 1.0}
            for region in ("all", "land", "sea")
        },
    }
    metrics_path.write_text(__import__("json").dumps(metrics))

    class FakeCatalog:
        def __init__(self, config):
            self.config = config
            self.shape = (2, 2)
            self.high_lat = np.asarray([2.0, 1.0])
            self.high_lon = np.asarray([100.0, 101.0])

    class FakeDataset:
        def __init__(self, catalog, split, statistics):
            self.times = [np.datetime64("2024-01-01"), np.datetime64("2024-01-02")]

        def __len__(self):
            return len(self.times)

        def __getitem__(self, index):
            return {
                "raw_target": torch.zeros(2, 2, 2),
                "raw_baseline": torch.full((2, 2, 2), 2.0),
                "prediction": torch.full((2, 2, 2), 0.5),
                "mask": torch.tensor([[[1.0, 0.0], [1.0, 0.0]]]),
            }

    class FakeInference:
        def __init__(self, stage, checkpoint_path, device, diffusion_config, config):
            self.statistics = object()
            self.payload = {
                "grid": {
                    "shape": [2, 2],
                    "latitude": torch.tensor([2.0, 1.0]),
                    "longitude": torch.tensor([100.0, 101.0]),
                }
            }

        def deterministic_batch(self, batch):
            return batch["prediction"]

    for name in (
        "_plot_summary",
        "_plot_overall_comparison",
        "_plot_case",
        "_plot_case_residual",
        "_plot_grid_residuals",
        "_plot_grid_error_comparison",
    ):
        monkeypatch.setattr(visualization, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(visualization, "NetCDFCatalog", FakeCatalog)
    monkeypatch.setattr(visualization, "UVDownscalerDataset", FakeDataset)
    monkeypatch.setattr(visualization, "WindInference", FakeInference)
    monkeypatch.setattr(visualization, "resolve_device", lambda _: torch.device("cpu"))
    monkeypatch.setattr(visualization, "inference_loader_batch_size", lambda *_: 1)
    monkeypatch.setattr(visualization, "close_worker_files", lambda _: None)
    config = SimpleNamespace(
        data=SimpleNamespace(cache_high_res=False),
        diffusion=SimpleNamespace(
            sampler_steps=18,
            ensemble_members=16,
            member_chunk_size=1,
            seed=1,
            sigma_min=0.002,
            sigma_max=80.0,
            rho=7.0,
        ),
    )

    paths = visualization.visualize_deterministic(
        config,
        checkpoint=checkpoint,
        metrics_json=metrics_path,
        output_dir=tmp_path / "report",
    )

    metadata = __import__("json").loads(paths["metadata"].read_text())
    assert not Path(metadata["checkpoint"]).is_absolute()
    assert Path(metadata["checkpoint"]).resolve() == checkpoint.resolve()
    assert not Path(metadata["metrics_json"]).is_absolute()
    assert metadata["summary_matches_grid_sample_scope"] == "unknown"
    assert metadata["source_json_pooled_comparison"]["same_scope_comparison_valid"] is False
    assert metadata["source_json_pooled_comparison"]["overall_region_deltas"]["all"]["vector_rmse"][
        "model_delta_mps"
    ] == pytest.approx(np.sqrt(0.5) - 1.0)
    assert metadata["inference_summary"]["regions_and_speed_bins"]["all"][
        "model_vector_rmse_mps"
    ] == pytest.approx(np.sqrt(0.5))
    assert metadata["case_selection"]["selected"]["model_degradation"] is None
    with np.load(paths["grid_statistics"]) as grid:
        np.testing.assert_array_equal(grid["latitude_deg_n"], [2.0, 1.0])
        np.testing.assert_array_equal(grid["longitude_deg_e"], [100.0, 101.0])
    rendered_summary = __import__("json").loads(paths["evaluation_summary"].read_text())
    source_summary = __import__("json").loads(metrics_path.read_text())
    assert Path(rendered_summary["checkpoint"]).resolve() == checkpoint.resolve()
    assert {key: value for key, value in rendered_summary.items() if key != "checkpoint"} == {
        key: value for key, value in source_summary.items() if key != "checkpoint"
    }
