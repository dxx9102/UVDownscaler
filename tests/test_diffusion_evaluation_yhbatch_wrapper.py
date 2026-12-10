from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).parents[1]
WRAPPER = ROOT / "scripts" / "submit_diffusion_evaluation_yhbatch.sh"
JOB = ROOT / "scripts" / "evaluate_diffusion_yhbatch.sh"


def run_wrapper(
    tmp_path: Path, *arguments: str, yhbatch_status: int = 0
) -> subprocess.CompletedProcess[str]:
    repo = tmp_path / "repo"
    scripts = repo / "scripts"
    scripts.mkdir(parents=True)
    shutil.copy2(WRAPPER, scripts / WRAPPER.name)
    (scripts / WRAPPER.name).chmod(0o755)
    data = tmp_path / "data"
    data.mkdir()
    checkpoint = tmp_path / "diffusion.ckpt"
    checkpoint.touch()
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    capture = tmp_path / "yhbatch.args"
    fake = fake_bin / "yhbatch"
    fake.write_text(
        '#!/usr/bin/env bash\nprintf \'%s\\n\' "$@" > "$CAPTURE"\nexit "$YHBATCH_STATUS"\n'
    )
    fake.chmod(0o755)
    date = fake_bin / "date"
    date.write_text("#!/usr/bin/env bash\nprintf '%s\\n' 20261210-120000\n")
    date.chmod(0o755)
    environment = os.environ.copy()
    environment.update(
        PATH=f"{fake_bin}:{environment['PATH']}",
        CAPTURE=str(capture),
        UVDOWNSCALER_DATA_ROOT=str(data),
        YHBATCH_STATUS=str(yhbatch_status),
    )
    return subprocess.run(
        [str(scripts / WRAPPER.name), "--checkpoint", str(checkpoint), *arguments],
        cwd=repo,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )


def test_wrapper_forwards_val_and_managed_outputs(tmp_path: Path) -> None:
    result = run_wrapper(
        tmp_path, "--split", "val", "--limit", "2", "--set", "diffusion.member_chunk_size=4"
    )
    assert result.returncode == 0, result.stderr
    run_dir = Path(
        next(
            line.split(": ", 1)[1]
            for line in result.stdout.splitlines()
            if line.startswith("run directory:")
        )
    )
    assert run_dir.name == "diffusion-evaluation-20261210-120000"
    arguments = (tmp_path / "yhbatch.args").read_text().splitlines()
    assert arguments[:6] == [
        "-p",
        "a800x_595",
        "-G",
        "1",
        "-o",
        str(run_dir / "logs/yhbatch.log"),
    ]
    assert "val" in arguments
    assert "diffusion.member_chunk_size=4" in arguments
    assert str(run_dir / "metrics/diffusion_val.json") in arguments
    assert str(run_dir / "metrics/timing.txt") in arguments


def test_wrapper_rejects_nonpositive_limit_and_invalid_split(tmp_path: Path) -> None:
    for arguments, expected in (
        (("--limit", "0"), "positive integer"),
        (("--split", "train"), "val or test"),
    ):
        result = run_wrapper(tmp_path / expected.replace(" ", "-"), *arguments)
        assert result.returncode == 2
        assert expected in result.stderr


def test_wrapper_returns_yhbatch_failure_status(tmp_path: Path) -> None:
    result = run_wrapper(tmp_path, yhbatch_status=17)
    assert result.returncode == 17
    assert "submission exit status: 17" in result.stdout


def run_job_with_fake_cli(tmp_path: Path, status: int) -> subprocess.CompletedProcess[str]:
    data = tmp_path / "data"
    data.mkdir()
    checkpoint = tmp_path / "diffusion.ckpt"
    checkpoint.touch()
    fake_cli = tmp_path / "fake-uvdownscaler"
    fake_cli.write_text(
        '#!/usr/bin/env bash\nprintf \'%s\\n\' "$@" > "$FAKE_CAPTURE"\nexit "$FAKE_STATUS"\n'
    )
    fake_cli.chmod(0o755)
    job = tmp_path / "evaluate-job.sh"
    job_text = JOB.read_text()
    job_text = job_text.replace("  uvdownscaler evaluate \\\n", f'  "{fake_cli}" evaluate \\\n')
    job.write_text(job_text)
    job.chmod(0o755)
    environment = os.environ.copy()
    environment.update(
        UVDOWNSCALER_DATA_ROOT=str(data),
        FAKE_CAPTURE=str(tmp_path / "job.args"),
        FAKE_STATUS=str(status),
    )
    return subprocess.run(
        [
            str(job),
            "--checkpoint",
            str(checkpoint),
            "--split",
            "val",
            "--output",
            str(tmp_path / "metrics.json"),
            "--timing",
            str(tmp_path / "timing.txt"),
            "--limit",
            "2",
            "--set",
            "diffusion.member_chunk_size=4",
        ],
        text=True,
        capture_output=True,
        env=environment,
        check=False,
    )


def test_job_records_time_and_forwards_arguments_on_success(tmp_path: Path) -> None:
    result = run_job_with_fake_cli(tmp_path, 0)
    assert result.returncode == 0, result.stderr
    timing = (tmp_path / "timing.txt").read_text()
    assert "elapsed_seconds=" in timing
    assert "user_seconds=" in timing
    assert "system_seconds=" in timing
    assert "max_rss_kb=" in timing
    arguments = (tmp_path / "job.args").read_text().splitlines()
    assert arguments[:6] == [
        "evaluate",
        "--config",
        "configs/default.yaml",
        "--data-root",
        str(tmp_path / "data"),
        "--stage",
    ]
    assert "val" in arguments
    assert "2" in arguments
    assert "diffusion.member_chunk_size=4" in arguments


def test_job_preserves_cli_failure_status_and_time_output(tmp_path: Path) -> None:
    result = run_job_with_fake_cli(tmp_path, 17)
    assert result.returncode == 17
    assert "Command exited with non-zero status 17" in result.stdout
    assert "elapsed_seconds=" in (tmp_path / "timing.txt").read_text()
