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
