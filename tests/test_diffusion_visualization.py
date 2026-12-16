from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import uvdownscaler.inference as inference_module
import uvdownscaler.visualization as visualization
from uvdownscaler.data import ResidualStatistics


def _region_metrics(value: float) -> dict[str, dict[str, float]]:
    return {
        region: {
            "vector_rmse": value,
            "wind_speed_rmse": value / 2.0,
        }
        for region in ("all", "land", "sea")
    }


def _metrics(
    *,
    stage: str,
    checkpoint: Path,
    ensemble_members: int,
) -> dict:
    return {
        "stage": stage,
        "split": "test",
        "checkpoint": str(checkpoint),
        "samples": 7,
        "ensemble_members": ensemble_members,
        "metrics": _region_metrics(1.0),
        "baseline_metrics": _region_metrics(2.0),
    }


def _checkpoint_payload(deterministic_checkpoint: Path) -> dict:
    return {
        "stage": "diffusion",
        "config": {
            "diffusion": {
                "sampler_steps": 7,
                "ensemble_members": 3,
                "member_chunk_size": 2,
                "seed": 100,
                "sigma_min": 0.01,
                "sigma_max": 40.0,
                "rho": 5.0,
                "inference_batch_size": 2,
            },
            "training": {"deterministic_checkpoint": str(deterministic_checkpoint)},
        },
    }


def _write_case_report(tmp_path: Path, deterministic_checkpoint: Path) -> Path:
    report = tmp_path / "case-report"
    report.mkdir()
    (report / "metadata.json").write_text(
        json.dumps(
            {
                "checkpoint": str(deterministic_checkpoint),
                "inference_split": "test",
                "metrics_json_samples": 7,
                "inference_samples": 7,
                "case_selection": {
                    "selected": {
                        "typical": {"index": 2, "timestamp": "2024-01-01T02:00:00"},
                        "degradation": {"index": 5, "timestamp": "2024-01-02T01:00:00"},
                        "missing": None,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    return report


def test_load_fixed_cases_uses_only_non_null_selected_entries(tmp_path: Path) -> None:
    report = _write_case_report(tmp_path, tmp_path / "deterministic.ckpt")

    report_dir, metadata, cases = visualization.load_fixed_cases(report)

    assert report_dir == report.resolve()
    assert metadata["checkpoint"] == str(tmp_path / "deterministic.ckpt")
    assert cases == [
        {"label": "typical", "index": 2, "timestamp": "2024-01-01T02:00:00"},
        {"label": "degradation", "index": 5, "timestamp": "2024-01-02T01:00:00"},
    ]


@pytest.mark.parametrize(
    ("selected", "message"),
    [
        (
            {
                "first": {"index": 2, "timestamp": "2024-01-01T02:00:00"},
                "second": {"index": 2, "timestamp": "2024-01-02T01:00:00"},
            },
            "original index 2 is duplicated",
        ),
        (
            {
                "first": {"index": 2, "timestamp": "2024-01-01T02:00:00"},
                "second": {"index": 3, "timestamp": "2024-01-01T02:00:00"},
            },
            "timestamp .* is duplicated",
        ),
        (
            {"first": {"index": 2, "timestamp": "2024-01-01 02:00:00"}},
            "ISO timestamp with 'T'",
        ),
    ],
)
def test_load_fixed_cases_rejects_invalid_uniqueness(
    tmp_path: Path, selected: dict, message: str
) -> None:
    report = tmp_path / "case-report"
    report.mkdir()
    (report / "metadata.json").write_text(
        json.dumps(
            {
                "checkpoint": "deterministic.ckpt",
                "inference_split": "test",
                "case_selection": {"selected": selected},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=message):
        visualization.load_fixed_cases(report)


def test_load_fixed_cases_rejects_non_test_report_scope(tmp_path: Path) -> None:
    report = tmp_path / "case-report"
    report.mkdir()
    (report / "metadata.json").write_text(
        json.dumps(
            {
                "checkpoint": "deterministic.ckpt",
                "inference_split": "val",
                "case_selection": {
                    "selected": {"typical": {"index": 0, "timestamp": "2024-01-01T00:00:00"}}
                },
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="inference_split='test'"):
        visualization.load_fixed_cases(report)


def test_diffusion_input_validation_checks_samples_baseline_and_checkpoints(
    tmp_path: Path,
) -> None:
    diffusion_checkpoint = tmp_path / "diffusion.ckpt"
    deterministic_checkpoint = tmp_path / "deterministic.ckpt"
    diffusion_metrics = _metrics(
        stage="diffusion", checkpoint=diffusion_checkpoint, ensemble_members=3
    )
    deterministic_metrics = _metrics(
        stage="deterministic", checkpoint=deterministic_checkpoint, ensemble_members=1
    )
    report_metadata = {"checkpoint": str(deterministic_checkpoint)}

    settings, validated_checkpoint = visualization._validate_diffusion_visualization_inputs(
        checkpoint_path=diffusion_checkpoint,
        deterministic_checkpoint_path=deterministic_checkpoint,
        case_report_metadata=report_metadata,
        diffusion_metrics=diffusion_metrics,
        deterministic_metrics=deterministic_metrics,
        checkpoint_payload=_checkpoint_payload(deterministic_checkpoint),
    )
    assert settings["sampler_steps"] == 7
    assert settings["inference_batch_size"] == 2
    assert validated_checkpoint == deterministic_checkpoint

    deterministic_metrics["baseline_metrics"]["all"]["vector_rmse"] += 0.1
    with pytest.raises(ValueError, match="Baseline metrics differ"):
        visualization._validate_diffusion_visualization_inputs(
            checkpoint_path=diffusion_checkpoint,
            deterministic_checkpoint_path=deterministic_checkpoint,
            case_report_metadata=report_metadata,
            diffusion_metrics=diffusion_metrics,
            deterministic_metrics=deterministic_metrics,
            checkpoint_payload=_checkpoint_payload(deterministic_checkpoint),
        )

    deterministic_metrics["baseline_metrics"]["all"]["vector_rmse"] -= 0.1
    deterministic_metrics["samples"] = 6
    with pytest.raises(ValueError, match="sample counts differ"):
        visualization._validate_diffusion_visualization_inputs(
            checkpoint_path=diffusion_checkpoint,
            deterministic_checkpoint_path=deterministic_checkpoint,
            case_report_metadata=report_metadata,
            diffusion_metrics=diffusion_metrics,
            deterministic_metrics=deterministic_metrics,
            checkpoint_payload=_checkpoint_payload(deterministic_checkpoint),
        )

    deterministic_metrics["samples"] = 7
    report_metadata["metrics_json_samples"] = 6
    with pytest.raises(ValueError, match="metrics_json_samples does not match"):
        visualization._validate_diffusion_visualization_inputs(
            checkpoint_path=diffusion_checkpoint,
            deterministic_checkpoint_path=deterministic_checkpoint,
            case_report_metadata=report_metadata,
            diffusion_metrics=diffusion_metrics,
            deterministic_metrics=deterministic_metrics,
            checkpoint_payload=_checkpoint_payload(deterministic_checkpoint),
        )


def test_diffusion_aggregate_and_case_plots_write_png_and_pdf(tmp_path: Path) -> None:
    regions = ("all", "land", "sea")
    bin_names = ("speed_0_3", "speed_3_5")
    months = ("2024-01", "2024-02")

    def full_metrics() -> dict:
        metrics = {
            region: {
                "vector_rmse": 1.0,
                "wind_speed_rmse": 0.5,
                "mae": 0.75,
                "u_bias": 0.1,
                "v_bias": -0.2,
                "wind_direction_mae_deg": 25.0,
                "wind_direction_rmse_deg": 40.0,
                "fair_crps": 0.4,
                "spread": 0.8,
                "spread_skill": 0.9,
                "spread_skill_correlation": 0.3,
            }
            for region in regions
        }
        return {
            "metrics": metrics,
            "baseline_metrics": {
                region: {
                    "vector_rmse": 2.0,
                    "wind_speed_rmse": 1.0,
                    "mae": 1.5,
                    "u_bias": 0.3,
                    "v_bias": -0.1,
                    "wind_direction_mae_deg": 35.0,
                    "wind_direction_rmse_deg": 50.0,
                }
                for region in regions
            },
            "speed_bins": {
                name: {
                    "metrics": metrics,
                    "baseline_metrics": {
                        region: {"vector_rmse": 2.0, "wind_speed_rmse": 1.0} for region in regions
                    },
                    "vector_squared_error_shares": {region: 0.5 for region in regions},
                    "baseline_vector_squared_error_shares": {region: 0.6 for region in regions},
                }
                for name in bin_names
            },
            "monthly": {
                month: {
                    "metrics": metrics,
                    "baseline_metrics": {region: {"vector_rmse": 2.0} for region in regions},
                }
                for month in months
            },
        }

    outputs = visualization._plot_diffusion_aggregates(full_metrics(), full_metrics(), tmp_path)
    assert len(outputs) == 10
    assert all(path.is_file() for path in outputs)
    assert {
        "aggregate_error_components.png",
        "aggregate_error_components.pdf",
    }.issubset({path.name for path in outputs})

    target = np.ones((2, 2, 2), dtype=np.float32)
    case_outputs = visualization._plot_diffusion_case(
        {"label": "typical", "timestamp": "2024-01-01T00:00:00", "seed": 11},
        target,
        target + 0.5,
        target + 0.2,
        target + 0.1,
        np.asarray([2.0, 1.0]),
        np.asarray([100.0, 101.0]),
        tmp_path,
    )
    assert [path.name for path in case_outputs] == ["case_typical.png", "case_typical.pdf"]

    broken = full_metrics()
    broken["speed_bins"]["speed_0_3"]["metrics"] = {
        region: {"wind_speed_rmse": 0.5} for region in regions
    }
    with pytest.raises(ValueError, match="Diffusion metrics JSON is missing speed_bins"):
        visualization._plot_diffusion_aggregates(broken, full_metrics(), tmp_path / "broken")

    missing_component = full_metrics()
    missing_component["metrics"]["all"].pop("mae")
    with pytest.raises(ValueError, match=r"Diffusion metrics JSON is missing metrics\.all\.mae"):
        visualization._validate_diffusion_aggregate_metrics(missing_component, full_metrics())


def test_visualize_diffusion_samples_only_fixed_cases_with_original_index_seed(
    tmp_path: Path, monkeypatch
) -> None:
    diffusion_checkpoint = tmp_path / "diffusion.ckpt"
    deterministic_checkpoint = tmp_path / "deterministic.ckpt"
    diffusion_checkpoint.touch()
    deterministic_checkpoint.touch()
    diffusion_metrics_path = tmp_path / "diffusion_test.json"
    deterministic_metrics_path = tmp_path / "deterministic_test.json"
    diffusion_metrics = _metrics(
        stage="diffusion", checkpoint=diffusion_checkpoint, ensemble_members=3
    )
    deterministic_metrics = _metrics(
        stage="deterministic", checkpoint=deterministic_checkpoint, ensemble_members=1
    )
    diffusion_metrics_path.write_text(json.dumps(diffusion_metrics), encoding="utf-8")
    deterministic_metrics_path.write_text(json.dumps(deterministic_metrics), encoding="utf-8")
    report = _write_case_report(tmp_path, deterministic_checkpoint)
    test_times = [
        np.datetime64("2024-01-01T00:00:00"),
        np.datetime64("2024-01-01T01:00:00"),
        np.datetime64("2024-01-01T02:00:00"),
        np.datetime64("2024-01-01T03:00:00"),
        np.datetime64("2024-01-02T00:00:00"),
        np.datetime64("2024-01-02T01:00:00"),
        np.datetime64("2024-01-02T02:00:00"),
    ]
    calls: list[dict] = []

    class FakeCatalog:
        def __init__(self, config):
            self.shape = (2, 2)
            self.high_lat = np.asarray([2.0, 1.0])
            self.high_lon = np.asarray([100.0, 101.0])
            self.cached_times = []

        def times_for_split(self, split):
            assert split == "test"
            return test_times

        def ensure_high_res_cached(self, times):
            self.cached_times = list(times)

    class FakeDataset:
        def __init__(self, catalog, split, statistics):
            assert split == "test"
            self.times = catalog.times_for_split(split)

        def __len__(self):
            return len(self.times)

        def __getitem__(self, index):
            return {
                "raw_target": torch.zeros(2, 2, 2),
                "raw_baseline": torch.ones(2, 2, 2),
                "mask": torch.ones(1, 2, 2),
            }

    class FakeInference:
        def __init__(self, stage, checkpoint_path, device, diffusion_config, config):
            assert stage == "diffusion"
            assert checkpoint_path == str(diffusion_checkpoint.resolve())
            assert diffusion_config == visualization._checkpoint_sampling_settings(
                _checkpoint_payload(deterministic_checkpoint)
            )
            self.statistics = object()
            self.payload = {
                "grid": {
                    "shape": [2, 2],
                    "latitude": torch.tensor([2.0, 1.0]),
                    "longitude": torch.tensor([100.0, 101.0]),
                }
            }

        def deterministic_prediction(self, batch):
            calls.append({"kind": "deterministic"})
            prediction = torch.full((1, 2, 2, 2), 0.25)
            return prediction, torch.zeros_like(prediction)

        def diffusion_ensemble(self, batch, *, seed, deterministic):
            calls.append(
                {
                    "kind": "diffusion",
                    "seed": seed,
                    "reused_deterministic": deterministic is not None,
                }
            )
            members = torch.full((3, 1, 2, 2, 2), 0.5)
            return members, torch.full((1, 2, 2, 2), 0.5)

    monkeypatch.setattr(
        visualization,
        "load_checkpoint_payload",
        lambda _: _checkpoint_payload(deterministic_checkpoint),
    )
    monkeypatch.setattr(visualization, "resolve_device", lambda _: torch.device("cpu"))
    monkeypatch.setattr(visualization, "NetCDFCatalog", FakeCatalog)
    monkeypatch.setattr(visualization, "UVDownscalerDataset", FakeDataset)
    monkeypatch.setattr(visualization, "WindInference", FakeInference)
    monkeypatch.setattr(visualization, "close_worker_files", lambda _: None)
    monkeypatch.setattr(visualization, "_plot_diffusion_aggregates", lambda *args: [])
    monkeypatch.setattr(
        visualization,
        "_plot_diffusion_case",
        lambda case, *args: [Path(args[-1]) / f"case_{case['label']}.png"],
    )
    config = SimpleNamespace(data=SimpleNamespace(cache_high_res=False))

    paths = visualization.visualize_diffusion(
        config,
        checkpoint=diffusion_checkpoint,
        metrics_json=diffusion_metrics_path,
        base_metrics_json=deterministic_metrics_path,
        case_report=report,
        output_dir=tmp_path / "output",
    )

    diffusion_calls = [call for call in calls if call["kind"] == "diffusion"]
    deterministic_calls = [call for call in calls if call["kind"] == "deterministic"]
    assert len(diffusion_calls) == 2
    assert [call["seed"] for call in diffusion_calls] == [101, 102]
    assert all(call["reused_deterministic"] for call in diffusion_calls)
    # One explicit embedded deterministic plot call precedes each diffusion call.
    assert len(deterministic_calls) == 2
    summary = json.loads(paths["case_summary"].read_text(encoding="utf-8"))
    assert [case["index"] for case in summary["cases"]] == [2, 5]
    assert [case["seed"] for case in summary["cases"]] == [101, 102]
    copied_diffusion = json.loads(paths["diffusion_metrics"].read_text())
    copied_deterministic = json.loads(paths["deterministic_metrics"].read_text())
    assert not Path(copied_diffusion["checkpoint"]).is_absolute()
    assert Path(copied_diffusion["checkpoint"]).resolve() == diffusion_checkpoint.resolve()
    assert not Path(copied_deterministic["checkpoint"]).is_absolute()
    assert Path(copied_deterministic["checkpoint"]).resolve() == deterministic_checkpoint.resolve()
    assert {key: value for key, value in copied_diffusion.items() if key != "checkpoint"} == {
        key: value for key, value in diffusion_metrics.items() if key != "checkpoint"
    }
    assert {key: value for key, value in copied_deterministic.items() if key != "checkpoint"} == {
        key: value for key, value in deterministic_metrics.items() if key != "checkpoint"
    }
    metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    assert metadata["case_sampling"]["diffusion_ensemble_calls"] == 2
    assert metadata["validation"]["case_indices_and_timestamps_match_test_split"] is True
    for value in metadata["inputs"].values():
        assert not Path(value).is_absolute()
    for value in metadata["copied_metrics"].values():
        assert not Path(value).is_absolute()
    assert not Path(metadata["case_summary"]).is_absolute()
    assert all(not Path(value).is_absolute() for value in metadata["output_files"])


def test_real_wind_inference_reuses_supplied_deterministic_prediction(monkeypatch) -> None:
    class FakeDiffusionModel(torch.nn.Module):
        pass

    monkeypatch.setattr(inference_module, "EDMPrecond", FakeDiffusionModel)
    deterministic_calls = 0

    def counted_deterministic(model, batch, statistics):
        nonlocal deterministic_calls
        deterministic_calls += 1
        prediction = torch.full((1, 2, 2, 2), 0.25)
        residual = torch.full((1, 2, 2, 2), 0.1)
        return prediction, residual

    def fake_sample_heun(*args, **kwargs):
        return torch.zeros((2, 1, 2, 2, 2))

    monkeypatch.setattr(
        inference_module, "deterministic_physical_prediction", counted_deterministic
    )
    monkeypatch.setattr(
        inference_module,
        "build_deterministic_input",
        lambda wind, terrain, mask: torch.zeros((1, 8, 2, 2)),
    )
    monkeypatch.setattr(inference_module, "sample_heun", fake_sample_heun)

    inference = object.__new__(inference_module.WindInference)
    inference.model = FakeDiffusionModel()
    inference.deterministic = torch.nn.Identity()
    inference.residual_statistics = ResidualStatistics(0.0, 0.0, 1.0)
    inference.statistics = object()
    inference.device = torch.device("cpu")
    inference.members = 2
    inference.diffusion_steps = 2
    inference.member_chunk_size = 1
    inference.seed = 7
    inference.sigma_min = 0.01
    inference.sigma_max = 2.0
    inference.rho = 5.0
    batch = {
        "wind": torch.zeros((1, 6, 2, 2)),
        "terrain": torch.zeros((1, 1, 2, 2)),
        "mask": torch.ones((1, 1, 2, 2)),
        "time_features": torch.zeros((1, 4)),
    }

    deterministic = inference.deterministic_prediction(batch)
    assert deterministic_calls == 1
    members, mean = inference.diffusion_ensemble(batch, seed=9, deterministic=deterministic)
    assert deterministic_calls == 1
    assert members.shape == (2, 1, 2, 2, 2)
    assert mean.shape == (1, 2, 2, 2)

    inference.diffusion_ensemble(batch, seed=9)
    assert deterministic_calls == 2
