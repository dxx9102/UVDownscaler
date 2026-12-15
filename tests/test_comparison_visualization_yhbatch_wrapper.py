from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).parents[1]
WRAPPER = ROOT / "scripts" / "submit_comparison_visualization_yhbatch.sh"
JOB = ROOT / "scripts" / "visualize_comparison_yhbatch.sh"


def _inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    data = tmp_path / "data"
    data.mkdir()
    checkpoint = tmp_path / "diffusion.ckpt"
    checkpoint.write_text("checkpoint")
    case_report = tmp_path / "case-report"
    case_report.mkdir()
    (case_report / "metadata.json").write_text("{}")
    return data, checkpoint, case_report


def test_submit_wrapper_creates_comparison_report_and_submits_gpu_job(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    scripts = repo / "scripts"
    scripts.mkdir(parents=True)
    for source in (WRAPPER, JOB):
        destination = scripts / source.name
        shutil.copy2(source, destination)
        destination.chmod(0o755)
    data, checkpoint, case_report = _inputs(tmp_path)
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    capture = tmp_path / "yhbatch.args"
    fake_yhbatch = fake_bin / "yhbatch"
    fake_yhbatch.write_text('#!/usr/bin/env bash\nprintf \'%s\\n\' "$@" > "$CAPTURE"\n')
    fake_yhbatch.chmod(0o755)
    fake_date = fake_bin / "date"
    fake_date.write_text("#!/usr/bin/env bash\nprintf '%s\\n' 20261215-120000\n")
    fake_date.chmod(0o755)
    environment = os.environ.copy()
    environment.update(
        PATH=f"{fake_bin}:{environment['PATH']}",
        CAPTURE=str(capture),
        UVDOWNSCALER_DATA_ROOT=str(data),
    )

    result = subprocess.run(
        [
            str(scripts / WRAPPER.name),
            "--checkpoint",
            str(checkpoint),
            "--case-report",
            str(case_report),
        ],
        cwd=repo,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    run_dir = repo / "reports" / "comparison-visualization-20261215-120000"
    assert (run_dir / "logs").is_dir()
    arguments = capture.read_text().splitlines()
    assert arguments[:6] == [
        "-p",
        "a800x_595",
        "-G",
        "1",
        "-o",
        str(run_dir / "logs/yhbatch.log"),
    ]
    assert str(run_dir) in arguments
    assert str(checkpoint) in arguments
    assert str(case_report.resolve()) in arguments


def test_submit_wrapper_rejects_limit(tmp_path: Path) -> None:
    data, checkpoint, case_report = _inputs(tmp_path)
    environment = os.environ.copy()
    environment["UVDOWNSCALER_DATA_ROOT"] = str(data)

    result = subprocess.run(
        [
            str(WRAPPER),
            "--checkpoint",
            str(checkpoint),
            "--case-report",
            str(case_report),
            "--limit",
            "2",
        ],
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 2
    assert "--limit is not supported" in result.stderr


def test_job_wrapper_forwards_comparison_arguments(tmp_path: Path) -> None:
    data, checkpoint, case_report = _inputs(tmp_path)
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    capture = tmp_path / "uvdownscaler.args"
    fake_command = fake_bin / "uvdownscaler"
    fake_command.write_text('#!/usr/bin/env bash\nprintf \'%s\\n\' "$@" > "$CAPTURE"\n')
    fake_command.chmod(0o755)
    output_dir = tmp_path / "output"
    environment = os.environ.copy()
    environment.update(
        PATH=f"{fake_bin}:{environment['PATH']}",
        CAPTURE=str(capture),
        UVDOWNSCALER_DATA_ROOT=str(data),
    )

    result = subprocess.run(
        [
            str(JOB),
            "--checkpoint",
            str(checkpoint),
            "--case-report",
            str(case_report),
            "--output-dir",
            str(output_dir),
        ],
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    arguments = capture.read_text().splitlines()
    assert arguments[0] == "visualize-comparison"
    assert str(checkpoint) in arguments
    assert str(case_report) in arguments
    assert str(output_dir) in arguments
    assert "--limit" not in arguments
