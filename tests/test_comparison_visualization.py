from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib.axes
import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

import uvdownscaler.visualization as visualization
from uvdownscaler.cli import main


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


def test_comparison_validation_rejects_embedded_checkpoint_mismatch(tmp_path: Path) -> None:
    deterministic_checkpoint = tmp_path / "deterministic.ckpt"
    other_checkpoint = tmp_path / "other.ckpt"
    payload = _checkpoint_payload(deterministic_checkpoint)

    settings, checkpoint = visualization._validate_comparison_inputs(
        case_report_metadata={"checkpoint": str(deterministic_checkpoint)},
        checkpoint_payload=payload,
    )
    assert settings["seed"] == 100
    assert settings["ensemble_members"] == 3
    assert checkpoint == deterministic_checkpoint

    with pytest.raises(ValueError, match="embedded deterministic checkpoint does not match"):
        visualization._validate_comparison_inputs(
            case_report_metadata={"checkpoint": str(other_checkpoint)},
            checkpoint_payload=payload,
        )


def test_plot_comparison_case_uses_ordered_shared_scale_panels(tmp_path: Path, monkeypatch) -> None:
    captured: dict[str, list] = {"titles": [], "pcolormesh": [], "quiver": []}
    panel_axes: list[matplotlib.axes.Axes] = []
    original_subplots = plt.subplots
    original_pcolormesh = matplotlib.axes.Axes.pcolormesh
    original_quiver = matplotlib.axes.Axes.quiver
    original_set_title = matplotlib.axes.Axes.set_title

    def capture_subplots(*args, **kwargs):
        figure, axes = original_subplots(*args, **kwargs)
        panel_axes.extend(axes.flat)
        return figure, axes

    def capture_pcolormesh(axis, *args, **kwargs):
        if axis in panel_axes:
            captured["pcolormesh"].append((args, kwargs))
        return original_pcolormesh(axis, *args, **kwargs)

    def capture_quiver(axis, *args, **kwargs):
        captured["quiver"].append((args, kwargs))
        return original_quiver(axis, *args, **kwargs)

    def capture_title(axis, label, *args, **kwargs):
        captured["titles"].append(label)
        return original_set_title(axis, label, *args, **kwargs)

    monkeypatch.setattr(plt, "subplots", capture_subplots)
    monkeypatch.setattr(matplotlib.axes.Axes, "pcolormesh", capture_pcolormesh)
    monkeypatch.setattr(matplotlib.axes.Axes, "quiver", capture_quiver)
    monkeypatch.setattr(matplotlib.axes.Axes, "set_title", capture_title)

    def vector(u: float) -> np.ndarray:
        field = np.zeros((2, 3, 4), dtype=np.float32)
        field[0] = u
        return field

    target = vector(3.0)
    baseline = vector(4.0)
    deterministic = vector(5.0)
    deterministic[:, 0, 0] = np.nan
    diffusion = vector(6.0)
    outputs = visualization._plot_comparison_case(
        {"label": "typical", "timestamp": "2024-01-01T02:00:00", "seed": 101},
        target,
        baseline,
        deterministic,
        diffusion,
        np.asarray([2.0, 1.0, 0.0]),
        np.asarray([100.0, 101.0, 102.0, 103.0]),
        tmp_path,
    )

    assert captured["titles"] == [
        "Target",
        "Bilinear baseline",
        "Deterministic downscaling",
        "Diffusion ensemble mean",
    ]
    assert len(captured["pcolormesh"]) == 4
    assert all(call[1]["vmin"] == 0 for call in captured["pcolormesh"])
    assert all(call[1]["vmax"] == pytest.approx(6.0) for call in captured["pcolormesh"])
    assert all(np.isnan(call[0][2][0, 0]) for call in captured["pcolormesh"])
    assert len(captured["quiver"]) == 4
    quiver_scales = [call[1]["scale"] for call in captured["quiver"]]
    assert all(scale == pytest.approx(quiver_scales[0]) for scale in quiver_scales)
    assert all(call[1]["scale_units"] == "xy" for call in captured["quiver"])
    assert all(call[0][2].mask[0, 0] for call in captured["quiver"])
    assert [path.name for path in outputs] == ["typical.png", "typical.pdf"]
    assert all(path.is_file() for path in outputs)


def test_visualize_comparison_uses_only_selected_cases_and_reuses_deterministic(
    tmp_path: Path, monkeypatch
) -> None:
    diffusion_checkpoint = tmp_path / "diffusion.ckpt"
    deterministic_checkpoint = tmp_path / "deterministic.ckpt"
    diffusion_checkpoint.touch()
    deterministic_checkpoint.touch()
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
    events: list[dict] = []
    datasets: list = []

    class FakeCatalog:
        def __init__(self, config):
            self.shape = (2, 2)
            self.high_lat = np.asarray([2.0, 1.0])
            self.high_lon = np.asarray([100.0, 101.0])

        def times_for_split(self, split):
            assert split == "test"
            return test_times

        def ensure_high_res_cached(self, times):
            events.append({"kind": "cache", "times": list(times)})

    class FakeDataset:
        def __init__(self, catalog, split, statistics):
            assert split == "test"
            self.times = catalog.times_for_split(split)
            datasets.append(self)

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
            events.append({"kind": "deterministic"})
            prediction = torch.full((1, 2, 2, 2), 0.25)
            return prediction, torch.zeros_like(prediction)

        def diffusion_ensemble(self, batch, *, seed, deterministic):
            events.append(
                {
                    "kind": "diffusion",
                    "seed": seed,
                    "reused_deterministic": deterministic is not None,
                }
            )
            members = torch.full((3, 1, 2, 2, 2), 0.5)
            return members, torch.full((1, 2, 2, 2), 0.5)

    def fake_plot(case, target, baseline, deterministic, diffusion, lat, lon, output_dir):
        events.append({"kind": "plot", "label": case["label"]})
        return [Path(output_dir) / f"{case['label']}.png"]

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
    monkeypatch.setattr(visualization, "_plot_comparison_case", fake_plot)
    config = SimpleNamespace(data=SimpleNamespace(cache_high_res=False))

    paths = visualization.visualize_comparison(
        config,
        checkpoint=diffusion_checkpoint,
        case_report=report,
        output_dir=tmp_path / "output",
    )

    assert [event["kind"] for event in events] == [
        "deterministic",
        "diffusion",
        "plot",
        "deterministic",
        "diffusion",
        "plot",
    ]
    diffusion_calls = [event for event in events if event["kind"] == "diffusion"]
    assert [call["seed"] for call in diffusion_calls] == [101, 102]
    assert all(call["reused_deterministic"] for call in diffusion_calls)
    assert [plot["label"] for plot in events if plot["kind"] == "plot"] == [
        "typical",
        "degradation",
    ]
    assert datasets[0].times == test_times[2:3] + test_times[5:6]
    metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    assert metadata["panel_order"] == [
        "target",
        "bilinear_baseline",
        "deterministic",
        "diffusion_ensemble_mean",
    ]
    assert [case["index"] for case in metadata["cases"]] == [2, 5]
    assert [case["seed"] for case in metadata["cases"]] == [101, 102]
    assert metadata["case_sampling"]["diffusion_ensemble_calls"] == 2
    assert metadata["case_sampling"]["embedded_deterministic_predictions"] == 2
    assert metadata["validation"]["embedded_deterministic_checkpoint_matches_case_report"]


def test_visualize_comparison_rejects_grid_mismatch(tmp_path: Path, monkeypatch) -> None:
    diffusion_checkpoint = tmp_path / "diffusion.ckpt"
    deterministic_checkpoint = tmp_path / "deterministic.ckpt"
    diffusion_checkpoint.touch()
    deterministic_checkpoint.touch()
    report = _write_case_report(tmp_path, deterministic_checkpoint)

    class FakeCatalog:
        def __init__(self, config):
            self.shape = (2, 3)
            self.high_lat = np.asarray([2.0, 1.0])
            self.high_lon = np.asarray([100.0, 101.0])

    class FakeInference:
        def __init__(self, *args):
            self.payload = {
                "grid": {
                    "shape": [2, 2],
                    "latitude": torch.tensor([2.0, 1.0]),
                    "longitude": torch.tensor([100.0, 101.0]),
                }
            }

    monkeypatch.setattr(
        visualization,
        "load_checkpoint_payload",
        lambda _: _checkpoint_payload(deterministic_checkpoint),
    )
    monkeypatch.setattr(visualization, "resolve_device", lambda _: torch.device("cpu"))
    monkeypatch.setattr(visualization, "NetCDFCatalog", FakeCatalog)
    monkeypatch.setattr(visualization, "WindInference", FakeInference)

    with pytest.raises(ValueError, match=r"Checkpoint grid .* does not match data grid"):
        visualization.visualize_comparison(
            SimpleNamespace(data=SimpleNamespace(cache_high_res=False)),
            checkpoint=diffusion_checkpoint,
            case_report=report,
            output_dir=tmp_path / "output",
        )


def test_comparison_cli_passes_case_report_inputs(tmp_path: Path, monkeypatch) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "data:\n  root: ${UVDOWNSCALER_DATA_ROOT}\n"
        "  static_file: fj_HR.nc\n  static_feature_set: terrain-mask-v1\n"
        "split:\n  train_years: [2022]\n  val_years: [2023]\n  test_years: [2024]\n",
        encoding="utf-8",
    )
    calls = []

    def visualize(config, **kwargs):
        calls.append((config, kwargs))
        return {"metadata": tmp_path / "metadata.json"}

    monkeypatch.setattr("uvdownscaler.cli.visualize_comparison", visualize)
    monkeypatch.setenv("UVDOWNSCALER_DATA_ROOT", str(tmp_path))
    code = main(
        [
            "visualize-comparison",
            "--config",
            str(config_path),
            "--checkpoint",
            "diffusion.ckpt",
            "--case-report",
            "case-report",
            "--output-dir",
            "output",
        ]
    )

    assert code == 0
    assert len(calls) == 1
    _, kwargs = calls[0]
    assert kwargs == {
        "checkpoint": "diffusion.ckpt",
        "case_report": Path("case-report"),
        "output_dir": Path("output"),
    }
