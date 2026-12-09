from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).parents[1]
WRAPPER = ROOT / "scripts" / "submit_deterministic_visualization_yhbatch.sh"
JOB = ROOT / "scripts" / "visualize_deterministic_yhbatch.sh"


def test_wrapper_creates_timestamped_report_and_submits_gpu_job(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    scripts = repo / "scripts"
    scripts.mkdir(parents=True)
    for source in (WRAPPER, JOB):
        destination = scripts / source.name
        shutil.copy2(source, destination)
        destination.chmod(0o755)
    data = tmp_path / "data"
    data.mkdir()
    checkpoint = tmp_path / "model.ckpt"
    checkpoint.write_text("checkpoint")
    metrics = tmp_path / "deterministic_test.json"
    metrics.write_text("{}")
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    capture = tmp_path / "yhbatch.args"
    fake_yhbatch = fake_bin / "yhbatch"
    fake_yhbatch.write_text('#!/usr/bin/env bash\nprintf \'%s\\n\' "$@" > "$CAPTURE"\n')
    fake_yhbatch.chmod(0o755)
    fake_date = fake_bin / "date"
    fake_date.write_text("#!/usr/bin/env bash\nprintf '%s\\n' 20261208-120000\n")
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
            "--metrics-json",
            str(metrics),
            "--limit",
            "3",
        ],
        cwd=repo,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    run_dir = repo / "reports" / "deterministic-visualization-20261208-120000"
    assert (run_dir / "logs").is_dir()
    arguments = capture.read_text().splitlines()
    assert arguments[:6] == ["-p", "a800x_595", "-G", "1", "-o", str(run_dir / "logs/yhbatch.log")]
    assert str(run_dir) in arguments
    assert str(checkpoint) in arguments
    assert str(metrics) in arguments
    assert "3" in arguments
