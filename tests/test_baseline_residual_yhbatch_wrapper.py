from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).parents[1]
WRAPPER = ROOT / "scripts" / "prepare_baseline_residual_analysis_yhbatch.sh"


def _run_wrapper(tmp_path: Path, *arguments: str, exit_code: int = 0):
    repo = tmp_path / "repo"
    scripts = repo / "scripts"
    scripts.mkdir(parents=True)
    destination = scripts / WRAPPER.name
    shutil.copy2(WRAPPER, destination)
    destination.chmod(0o755)
    data_root = tmp_path / "data with spaces"
    data_root.mkdir()
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    capture = tmp_path / "yhbatch.args"
    calls = tmp_path / "yhbatch.calls"
    fake_yhbatch = fake_bin / "yhbatch"
    fake_yhbatch.write_text(
        f'#!/usr/bin/env bash\nprintf \'1\\n\' >> "$CALLS"\nprintf \'%s\\n\' "$@" > "$CAPTURE"\nexit {exit_code}\n'
    )
    fake_yhbatch.chmod(0o755)
    fake_date = fake_bin / "date"
    fake_date.write_text("#!/usr/bin/env bash\nprintf '%s\\n' 20261204-120000\n")
    fake_date.chmod(0o755)
    environment = os.environ.copy()
    environment["PATH"] = f"{fake_bin}:{environment['PATH']}"
    environment["CAPTURE"] = str(capture)
    environment["CALLS"] = str(calls)
    result = subprocess.run(
        [str(destination), "--data-root", str(data_root), *arguments],
        cwd=repo,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    return result, repo, capture, calls


def test_prepare_wrapper_submits_once_and_forwards_arguments(tmp_path: Path) -> None:
    result, repo, capture, calls = _run_wrapper(
        tmp_path, "--config", "configs/a b.yaml", "--limit", "3", "--set", "x=y with spaces"
    )
    assert result.returncode == 0, result.stderr
    arguments = capture.read_text().splitlines()
    run_dir = repo / "outputs" / "baseline-residual-analysis-20261204-120000"
    assert arguments[:6] == ["-p", "a800x_595", "-G", "1", "-o", str(run_dir / "logs/yhbatch.log")]
    assert "-c" not in arguments
    assert arguments[6:] == [
        str(repo / "scripts/analyze_baseline_residuals_yhbatch.sh"),
        "--config",
        str(repo / "configs/a b.yaml"),
        "--data-root",
        str(tmp_path / "data with spaces"),
        "--output-dir",
        str(run_dir / "results"),
        "--limit",
        "3",
        "--set",
        "x=y with spaces",
    ]
    assert result.stdout.count("yhbatch command:") == 1
    assert "submission completed successfully" in result.stdout
    assert calls.read_text().splitlines() == ["1"]


def test_prepare_wrapper_propagates_submission_failure(tmp_path: Path) -> None:
    result, _, capture, calls = _run_wrapper(tmp_path, exit_code=17)
    assert result.returncode == 17
    assert capture.exists()
    assert calls.read_text().splitlines() == ["1"]
    assert "submission failed with exit code 17" in result.stderr


def test_prepare_wrapper_does_not_submit_for_missing_data_root(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    scripts = repo / "scripts"
    scripts.mkdir(parents=True)
    destination = scripts / WRAPPER.name
    shutil.copy2(WRAPPER, destination)
    destination.chmod(0o755)
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    capture = tmp_path / "yhbatch.args"
    fake_yhbatch = fake_bin / "yhbatch"
    fake_yhbatch.write_text(f"#!/usr/bin/env bash\ntouch '{capture}'\n")
    fake_yhbatch.chmod(0o755)
    environment = os.environ.copy()
    environment["PATH"] = f"{fake_bin}:{environment['PATH']}"
    result = subprocess.run(
        [str(destination), "--data-root", str(tmp_path / "missing")],
        cwd=repo,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 2
    assert "not a directory" in result.stderr
    assert not capture.exists()


def test_prepare_wrapper_uses_project_config_by_default(tmp_path: Path) -> None:
    result, repo, capture, _ = _run_wrapper(tmp_path)
    assert result.returncode == 0, result.stderr
    arguments = capture.read_text().splitlines()
    assert arguments[arguments.index("--config") + 1] == str(repo / "configs/default.yaml")
