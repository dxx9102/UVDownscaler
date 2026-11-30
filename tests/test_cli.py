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
