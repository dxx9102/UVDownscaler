from __future__ import annotations

import json
from pathlib import Path

from uvdownscaler.cli import main


def test_inspect_data_cli_smoke(tmp_path: Path, synthetic_root: Path, capsys) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(
        "data:\n  root: ${UVDOWNSCALER_DATA_ROOT}\nsplit:\n  train_years: [2022]\n  val_years: [2023]\n  test_years: [2024]\ntraining:\n  accelerator: cpu\n  precision: 32-true\n",
        encoding="utf-8",
    )
    output = tmp_path / "inspection.json"
    code = main(
        [
            "inspect-data",
            "--config",
            str(config),
            "--data-root",
            str(synthetic_root),
            "--output",
            str(output),
        ]
    )
    assert code == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["split_samples"] == {"train": 2, "val": 4, "test": 1}
    assert report["static_grid"]["shape"] == [9, 15]
    assert "error:" not in capsys.readouterr().err


def test_prepare_statistics_cli_reuses_cache(
    tmp_path: Path, synthetic_root: Path, capsys, monkeypatch
) -> None:
    config = tmp_path / "config.yaml"
    statistics = tmp_path / "statistics.json"
    config.write_text(
        "data:\n  root: ${UVDOWNSCALER_DATA_ROOT}\n"
        f"  statistics_file: {statistics}\n"
        "split:\n  train_years: [2022]\n  val_years: [2023]\n  test_years: [2024]\n"
        "training:\n  accelerator: cpu\n  precision: 32-true\n",
        encoding="utf-8",
    )
    arguments = [
        "prepare-statistics",
        "--config",
        str(config),
        "--data-root",
        str(synthetic_root),
    ]
    calls = 0
    original_compute = __import__(
        "uvdownscaler.cli", fromlist=["compute_training_statistics"]
    ).compute_training_statistics

    def counted_compute(catalog):
        nonlocal calls
        calls += 1
        return original_compute(catalog)

    monkeypatch.setattr("uvdownscaler.cli.compute_training_statistics", counted_compute)
    assert main(arguments) == 0
    first = statistics.read_text(encoding="utf-8")
    assert main(arguments) == 0
    assert statistics.read_text(encoding="utf-8") == first
    assert "reused" in capsys.readouterr().out
    assert calls == 1
    assert main([*arguments, "--force"]) == 0
    assert calls == 2


def test_prepare_residual_statistics_cli_passes_arguments(
    tmp_path: Path, synthetic_root: Path, monkeypatch, capsys
) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "data:\n  root: ${UVDOWNSCALER_DATA_ROOT}\n"
        "split:\n  train_years: [2022]\n  val_years: [2023]\n  test_years: [2024]\n"
        "training:\n  accelerator: cpu\n  precision: 32-true\n",
        encoding="utf-8",
    )
    checkpoint = tmp_path / "deterministic.ckpt"
    cache_dir = tmp_path / "residual-cache"
    calls = []

    def prepare(config, *, checkpoint_path, force):
        calls.append((config, checkpoint_path, force))
        print("residual statistics: prepared")
        return None

    monkeypatch.setattr("uvdownscaler.cli.prepare_residual_statistics", prepare)
    code = main(
        [
            "prepare-residual-statistics",
            "--config",
            str(config_path),
            "--data-root",
            str(synthetic_root),
            "--set",
            f"diffusion.residual_statistics_dir={cache_dir}",
            "--checkpoint",
            str(checkpoint),
            "--force",
        ]
    )

    assert code == 0
    assert len(calls) == 1
    config, checkpoint_path, force = calls[0]
    assert config.data.root == str(synthetic_root)
    assert config.diffusion.residual_statistics_dir == str(cache_dir)
    assert checkpoint_path == checkpoint
    assert force is True
    assert "residual statistics: prepared" in capsys.readouterr().out


def test_visualize_diffusion_cli_passes_required_fixed_case_inputs(
    tmp_path: Path, monkeypatch
) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "data:\n  root: ${UVDOWNSCALER_DATA_ROOT}\n"
        "split:\n  train_years: [2022]\n  val_years: [2023]\n  test_years: [2024]\n",
        encoding="utf-8",
    )
    calls = []

    def visualize(config, **kwargs):
        calls.append((config, kwargs))
        return {"metadata": tmp_path / "metadata.json"}

    monkeypatch.setattr("uvdownscaler.cli.visualize_diffusion", visualize)
    monkeypatch.setenv("UVDOWNSCALER_DATA_ROOT", str(tmp_path))
    code = main(
        [
            "visualize-diffusion",
            "--config",
            str(config_path),
            "--checkpoint",
            "diffusion.ckpt",
            "--metrics-json",
            "diffusion.json",
            "--base-metrics-json",
            "deterministic.json",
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
        "metrics_json": Path("diffusion.json"),
        "base_metrics_json": Path("deterministic.json"),
        "case_report": Path("case-report"),
        "output_dir": Path("output"),
    }


def test_evaluate_cli_prints_portable_checkpoint_provenance(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "data:\n  root: ${UVDOWNSCALER_DATA_ROOT}\n"
        "split:\n  train_years: [2022]\n  val_years: [2023]\n  test_years: [2024]\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("UVDOWNSCALER_DATA_ROOT", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "uvdownscaler.cli.evaluate_split",
        lambda *args, **kwargs: {"checkpoint": str(tmp_path / "checkpoints" / "model.ckpt")},
    )

    code = main(
        [
            "evaluate",
            "--config",
            str(config_path),
            "--stage",
            "deterministic",
            "--checkpoint",
            "model.ckpt",
        ]
    )

    assert code == 0
    assert json.loads(capsys.readouterr().out) == {"checkpoint": "checkpoints/model.ckpt"}


def test_evaluate_period_cli_forwards_window_and_report_arguments(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "data:\n  root: ${UVDOWNSCALER_DATA_ROOT}\n"
        "split:\n  train_years: [2022]\n  val_years: [2023]\n  test_years: [2024]\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("UVDOWNSCALER_DATA_ROOT", str(tmp_path))
    calls = []

    def generate(config, **kwargs):
        calls.append((config, kwargs))
        return {
            "summary": tmp_path / "summary.md",
            "figures": tmp_path / "figures",
        }

    monkeypatch.setattr("uvdownscaler.cli.generate_period_report", generate)
    code = main(
        [
            "evaluate-period",
            "--config",
            str(config_path),
            "--deterministic-checkpoint",
            "deterministic.ckpt",
            "--diffusion-checkpoint",
            "diffusion.ckpt",
            "--start",
            "2023-11-01",
            "--end",
            "2024-03-01",
            "--output-dir",
            "reports/period-report",
            "--device",
            "cuda",
            "--limit",
            "3",
            "--set",
            "diffusion.member_chunk_size=4",
        ]
    )

    assert code == 0
    assert len(calls) == 1
    config, kwargs = calls[0]
    assert config.data.root == str(tmp_path)
    assert config.diffusion.member_chunk_size == 4
    assert kwargs == {
        "deterministic_checkpoint": "deterministic.ckpt",
        "diffusion_checkpoint": "diffusion.ckpt",
        "start": "2023-11-01",
        "end": "2024-03-01",
        "output_dir": Path("reports/period-report"),
        "device_request": "cuda",
        "limit": 3,
    }
    assert json.loads(capsys.readouterr().out) == {
        "summary": str(tmp_path / "summary.md"),
        "figures": str(tmp_path / "figures"),
    }
