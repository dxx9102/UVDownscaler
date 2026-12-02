from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).parents[1]
WRAPPER = ROOT / "scripts" / "submit_deterministic_evaluation_yhbatch.sh"
JOB = ROOT / "scripts" / "evaluate_deterministic_yhbatch.sh"


def run_wrapper(tmp_path: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    repo = tmp_path / "repo"
    scripts = repo / "scripts"
    scripts.mkdir(parents=True, exist_ok=True)
    for source in (WRAPPER, JOB):
        destination = scripts / source.name
        shutil.copy2(source, destination)
        destination.chmod(0o755)
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    checkpoint = tmp_path / "portable.ckpt"
    checkpoint.write_text("placeholder")
    capture = tmp_path / "yhbatch.args"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir(exist_ok=True)
    fake_yhbatch = fake_bin / "yhbatch"
    fake_yhbatch.write_text('#!/usr/bin/env bash\nprintf \'%s\\n\' "$@" > "$CAPTURE"\n')
    fake_yhbatch.chmod(0o755)
    fake_date = fake_bin / "date"
    fake_date.write_text("#!/usr/bin/env bash\nprintf '%s\\n' 20261202-120000\n")
    fake_date.chmod(0o755)
    environment = os.environ.copy()
    environment.update(
        PATH=f"{fake_bin}:{environment['PATH']}",
        CAPTURE=str(capture),
        UVDOWNSCALER_DATA_ROOT=str(data),
    )
    return subprocess.run(
        [str(scripts / WRAPPER.name), "--checkpoint", str(checkpoint), *arguments],
        cwd=repo,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )


def test_wrapper_isolates_metrics_and_forwards_evaluation_options(tmp_path: Path) -> None:
    result = run_wrapper(
        tmp_path, "--set", "evaluation.wind_direction_min_speed=1.0", "--limit", "2"
    )

    assert result.returncode == 0, result.stderr
    run_dir = Path(
        next(
            line.split(": ", 1)[1]
            for line in result.stdout.splitlines()
            if line.startswith("run directory:")
        )
    )
    assert run_dir.name == "deterministic-evaluation-20261202-120000"
    assert (run_dir / "logs").is_dir()
    assert (run_dir / "metrics").is_dir()
    arguments = (tmp_path / "yhbatch.args").read_text().splitlines()
    assert arguments[:6] == ["-p", "a800x_595", "-G", "1", "-o", str(run_dir / "logs/yhbatch.log")]
    assert "--checkpoint" in arguments
    assert str(tmp_path / "portable.ckpt") in arguments
    assert str(run_dir / "metrics/deterministic_test.json") in arguments
    assert "evaluation.wind_direction_min_speed=1.0" in arguments
    assert "2" in arguments


def test_wrapper_rejects_missing_checkpoint_and_managed_output(tmp_path: Path) -> None:
    missing = run_wrapper(tmp_path, "--checkpoint", str(tmp_path / "missing.ckpt"))
    assert missing.returncode == 2
    assert "checkpoint is not a file" in missing.stderr

    conflict = run_wrapper(tmp_path, "--output", str(tmp_path / "metrics.json"))
    assert conflict.returncode == 2
    assert "managed by" in conflict.stderr


def test_wrapper_rejects_fixed_option_equals_forms_and_data_root(tmp_path: Path) -> None:
    for option in (
        "--stage=diffusion",
        "--split=val",
        "--device=cpu",
        "--data-root=/tmp/other-data",
        "--set=data.root=/tmp/other-data",
    ):
        result = run_wrapper(tmp_path / option.lstrip("-").replace("=", "-"), option)
        assert result.returncode == 2, (option, result.stderr)
        assert "fixed" in result.stderr


def test_wrapper_rejects_argparse_style_option_abbreviations(tmp_path: Path) -> None:
    for option in ("--spl=val", "--dev=cpu", "--out=metrics.json", "--lim=2"):
        result = run_wrapper(tmp_path / option.lstrip("-").replace("=", "-"), option)
        assert result.returncode == 2, (option, result.stderr)
        assert "unsupported evaluation option" in result.stderr


def test_wrapper_resolves_relative_config_from_invocation_directory(tmp_path: Path) -> None:
    result = run_wrapper(tmp_path, "--config", "configs/custom.yaml")

    assert result.returncode == 0, result.stderr
    arguments = (tmp_path / "yhbatch.args").read_text().splitlines()
    config_index = arguments.index("--config")
    assert arguments[config_index + 1] == str(tmp_path / "repo" / "configs/custom.yaml")


def test_job_rejects_fixed_option_equals_forms(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    checkpoint = tmp_path / "portable.ckpt"
    checkpoint.write_text("placeholder")
    environment = os.environ.copy()
    environment["UVDOWNSCALER_DATA_ROOT"] = str(data)
    for option in ("--stage=diffusion", "--split=val", "--device=cpu", "--data-root=/tmp/other"):
        result = subprocess.run(
            [
                str(JOB),
                "--checkpoint",
                str(checkpoint),
                "--output",
                str(tmp_path / "metrics.json"),
                option,
            ],
            env=environment,
            text=True,
            capture_output=True,
            check=False,
        )
        assert result.returncode == 2, (option, result.stderr)
        assert "fixed" in result.stderr


def test_job_rejects_argparse_style_option_abbreviations(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    checkpoint = tmp_path / "portable.ckpt"
    checkpoint.write_text("placeholder")
    environment = os.environ.copy()
    environment["UVDOWNSCALER_DATA_ROOT"] = str(data)
    result = subprocess.run(
        [
            str(JOB),
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(tmp_path / "metrics.json"),
            "--spl=val",
        ],
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 2
    assert "unsupported evaluation option" in result.stderr
