from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
SUBMIT = ROOT / "scripts" / "submit_period_evaluation_yhbatch.sh"
JOB = ROOT / "scripts" / "evaluate_period_yhbatch.sh"


def run_wrapper(
    tmp_path: Path,
    *arguments: str,
    yhbatch_status: int = 0,
    include_required: bool = True,
    config_file: str | None = None,
) -> tuple[subprocess.CompletedProcess[str], dict[str, Path]]:
    repo = tmp_path / "repo"
    scripts = repo / "scripts"
    scripts.mkdir(parents=True)
    shutil.copy2(SUBMIT, scripts / SUBMIT.name)
    (scripts / SUBMIT.name).chmod(0o755)
    job_script = scripts / JOB.name
    job_script.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    job_script.chmod(0o755)
    configs = repo / "configs"
    configs.mkdir()
    (configs / "default.yaml").write_text("{}\n", encoding="utf-8")
    if config_file is not None:
        custom_config = repo / config_file
        custom_config.parent.mkdir(parents=True, exist_ok=True)
        custom_config.write_text("{}\n", encoding="utf-8")
    data = tmp_path / "data"
    data.mkdir()
    deterministic = tmp_path / "deterministic.ckpt"
    diffusion = tmp_path / "diffusion.ckpt"
    deterministic.touch()
    diffusion.touch()

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    capture = tmp_path / "yhbatch.args"
    fake_yhbatch = fake_bin / "yhbatch"
    fake_yhbatch.write_text(
        '#!/usr/bin/env bash\nprintf \'%s\\n\' "$@" > "$CAPTURE"\nexit "$YHBATCH_STATUS"\n',
        encoding="utf-8",
    )
    fake_yhbatch.chmod(0o755)
    fake_date = fake_bin / "date"
    fake_date.write_text("#!/usr/bin/env bash\nprintf '%s\\n' 20261210-120000\n", encoding="utf-8")
    fake_date.chmod(0o755)

    environment = os.environ.copy()
    environment.update(
        PATH=f"{fake_bin}:{environment['PATH']}",
        CAPTURE=str(capture),
        UVDOWNSCALER_DATA_ROOT=str(data),
        YHBATCH_STATUS=str(yhbatch_status),
    )
    command = [str(scripts / SUBMIT.name)]
    if include_required:
        command.extend(
            [
                "--deterministic-checkpoint",
                str(deterministic),
                "--diffusion-checkpoint",
                str(diffusion),
                "--start",
                "2023-11-01",
                "--end",
                "2024-03-01",
            ]
        )
    command.extend(arguments)
    result = subprocess.run(
        command,
        cwd=repo,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    paths = {
        "repo": repo,
        "data": data,
        "deterministic": deterministic,
        "diffusion": diffusion,
        "capture": capture,
    }
    return result, paths


def test_submit_wrapper_creates_timestamped_report_and_forwards_options(
    tmp_path: Path,
) -> None:
    result, paths = run_wrapper(
        tmp_path,
        "--limit",
        "2",
        "--set",
        "diffusion.member_chunk_size=4",
    )

    assert result.returncode == 0, result.stderr
    run_dir = Path(
        next(
            line.split(": ", 1)[1]
            for line in result.stdout.splitlines()
            if line.startswith("run directory:")
        )
    )
    assert run_dir == paths["repo"] / "reports" / "period-evaluation-20261210-120000"
    assert (run_dir / "logs").is_dir()
    arguments = paths["capture"].read_text(encoding="utf-8").splitlines()
    assert arguments[:6] == [
        "-p",
        "a800x_595",
        "-G",
        "1",
        "-o",
        str(run_dir / "logs/yhbatch.log"),
    ]
    assert arguments[6] == str(paths["repo"] / "scripts/evaluate_period_yhbatch.sh")
    assert arguments[arguments.index("--deterministic-checkpoint") + 1] == str(
        paths["deterministic"]
    )
    assert arguments[arguments.index("--diffusion-checkpoint") + 1] == str(paths["diffusion"])
    assert arguments[arguments.index("--start") + 1] == "2023-11-01"
    assert arguments[arguments.index("--end") + 1] == "2024-03-01"
    assert arguments[arguments.index("--output-dir") + 1] == str(run_dir)
    assert arguments[arguments.index("--config") + 1] == str(paths["repo"] / "configs/default.yaml")
    assert arguments[-4:] == [
        "--limit",
        "2",
        "--set",
        "diffusion.member_chunk_size=4",
    ]


def test_submit_wrapper_resolves_command_line_config_from_invocation_dir(
    tmp_path: Path,
) -> None:
    result, paths = run_wrapper(tmp_path, "--config", "custom.yaml", config_file="custom.yaml")
    assert result.returncode == 0, result.stderr
    arguments = paths["capture"].read_text(encoding="utf-8").splitlines()
    assert arguments[arguments.index("--config") + 1] == str(paths["repo"] / "custom.yaml")


def test_submit_wrapper_rejects_missing_config(tmp_path: Path) -> None:
    result, _ = run_wrapper(tmp_path, "--config", "missing.yaml")
    assert result.returncode == 2
    assert "config is not a file" in result.stderr


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (("--output-dir", "reports/custom"), "--output-dir is managed by the wrapper"),
        (("--device=cpu",), "--device is fixed by the wrapper"),
        (("--set", "data.root=/tmp/other"), "data.root is fixed by the wrapper"),
        (("--limit", "0"), "positive integer"),
    ],
)
def test_submit_wrapper_rejects_managed_or_invalid_options(
    tmp_path: Path, arguments: tuple[str, ...], message: str
) -> None:
    result, _ = run_wrapper(tmp_path, *arguments)
    assert result.returncode == 2
    assert message in result.stderr


def test_submit_wrapper_requires_checkpoints_and_period(tmp_path: Path) -> None:
    result, _ = run_wrapper(tmp_path, include_required=False)
    assert result.returncode == 2
    assert "both checkpoints, --start, and --end are required" in result.stderr


def test_submit_wrapper_returns_yhbatch_failure_status(tmp_path: Path) -> None:
    result, _ = run_wrapper(tmp_path, yhbatch_status=17)
    assert result.returncode == 17
    assert "submission exit status: 17" in result.stdout


def run_job_with_fake_cli(
    tmp_path: Path, status: int
) -> tuple[subprocess.CompletedProcess[str], Path]:
    data = tmp_path / "data"
    data.mkdir()
    deterministic = tmp_path / "deterministic.ckpt"
    diffusion = tmp_path / "diffusion.ckpt"
    deterministic.touch()
    diffusion.touch()
    report = tmp_path / "report"
    fake_cli = tmp_path / "fake-uvdownscaler"
    fake_cli.write_text(
        '#!/usr/bin/env bash\nprintf \'%s\\n\' "$@" > "$FAKE_CAPTURE"\nexit "$FAKE_STATUS"\n',
        encoding="utf-8",
    )
    fake_cli.chmod(0o755)
    job = tmp_path / "evaluate-period-job.sh"
    job_text = JOB.read_text(encoding="utf-8").replace(
        "  uvdownscaler evaluate-period \\\n",
        f'  "{fake_cli}" evaluate-period \\\n',
    )
    assert str(fake_cli) in job_text
    job.write_text(job_text, encoding="utf-8")
    job.chmod(0o755)
    capture = tmp_path / "job.args"
    environment = os.environ.copy()
    environment.update(
        UVDOWNSCALER_DATA_ROOT=str(data),
        FAKE_CAPTURE=str(capture),
        FAKE_STATUS=str(status),
    )
    result = subprocess.run(
        [
            str(job),
            "--deterministic-checkpoint",
            str(deterministic),
            "--diffusion-checkpoint",
            str(diffusion),
            "--start",
            "2023-11-01",
            "--end",
            "2024-03-01",
            "--output-dir",
            str(report),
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
    return result, capture


def test_job_records_time_and_forwards_arguments_on_success(tmp_path: Path) -> None:
    result, capture = run_job_with_fake_cli(tmp_path, 0)
    assert result.returncode == 0, result.stderr
    timing = (tmp_path / "report" / "logs" / "timing.txt").read_text(encoding="utf-8")
    assert "elapsed_seconds=" in timing
    assert "user_seconds=" in timing
    assert "system_seconds=" in timing
    assert "max_rss_kb=" in timing
    arguments = capture.read_text(encoding="utf-8").splitlines()
    assert arguments[:6] == [
        "evaluate-period",
        "--config",
        "configs/default.yaml",
        "--data-root",
        str(tmp_path / "data"),
        "--deterministic-checkpoint",
    ]
    assert arguments[arguments.index("--diffusion-checkpoint") + 1] == str(
        tmp_path / "diffusion.ckpt"
    )
    assert arguments[arguments.index("--start") + 1] == "2023-11-01"
    assert arguments[arguments.index("--end") + 1] == "2024-03-01"
    assert arguments[arguments.index("--output-dir") + 1] == str(tmp_path / "report")
    assert arguments[arguments.index("--device") + 1] == "cuda"
    assert arguments[-4:] == [
        "--limit",
        "2",
        "--set",
        "diffusion.member_chunk_size=4",
    ]


def test_job_preserves_cli_failure_status_and_time_output(tmp_path: Path) -> None:
    result, _ = run_job_with_fake_cli(tmp_path, 17)
    assert result.returncode == 17
    assert "Command exited with non-zero status 17" in result.stdout
    timing = (tmp_path / "report" / "logs" / "timing.txt").read_text(encoding="utf-8")
    assert "elapsed_seconds=" in timing
