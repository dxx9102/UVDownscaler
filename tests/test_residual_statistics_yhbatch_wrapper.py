from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).parents[1]
WRAPPER = ROOT / "scripts" / "submit_residual_statistics_yhbatch.sh"


def _run_wrapper(
    tmp_path: Path,
    *arguments: str,
    environment_data: bool = True,
    env_file_data: Path | None = None,
    yhbatch_status: int = 0,
) -> tuple[subprocess.CompletedProcess[str], Path, Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    repo = tmp_path / "repo"
    scripts = repo / "scripts"
    scripts.mkdir(parents=True, exist_ok=True)
    wrapper = scripts / WRAPPER.name
    shutil.copy2(WRAPPER, wrapper)
    wrapper.chmod(0o755)
    if env_file_data:
        (repo / ".env").write_text(f'export UVDOWNSCALER_DATA_ROOT="{env_file_data}"\n')

    data_root = tmp_path / "data dir"
    data_root.mkdir(exist_ok=True)
    checkpoint = tmp_path / "deterministic.ckpt"
    checkpoint.touch()
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir(exist_ok=True)
    capture = tmp_path / "yhbatch.args"
    fake_yhbatch = fake_bin / "yhbatch"
    fake_yhbatch.write_text(
        '#!/usr/bin/env bash\nprintf \'%s\\n\' "$@" > "$CAPTURE"\nexit "${YHBATCH_STATUS:-0}"\n'
    )
    fake_yhbatch.chmod(0o755)
    fake_date = fake_bin / "date"
    fake_date.write_text("#!/usr/bin/env bash\nprintf '%s\\n' 20261209-120000\n")
    fake_date.chmod(0o755)
    environment = os.environ.copy()
    environment["PATH"] = f"{fake_bin}:{environment['PATH']}"
    environment["CAPTURE"] = str(capture)
    environment["YHBATCH_STATUS"] = str(yhbatch_status)
    if environment_data:
        environment["UVDOWNSCALER_DATA_ROOT"] = str(data_root)
    else:
        environment.pop("UVDOWNSCALER_DATA_ROOT", None)
    result = subprocess.run(
        [str(wrapper), "--checkpoint", str(checkpoint), *arguments],
        cwd=repo,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    return result, repo, capture


def _run_dir(result: subprocess.CompletedProcess[str]) -> Path:
    return Path(
        next(
            line.split(": ", 1)[1]
            for line in result.stdout.splitlines()
            if line.startswith("run directory:")
        )
    )


def test_wrapper_forwards_paths_options_and_timestamped_log(tmp_path: Path) -> None:
    result, repo, capture = _run_wrapper(
        tmp_path,
        "--config",
        "custom config.yaml",
        "--set",
        "data.window=4",
        "--force",
    )

    assert result.returncode == 0, result.stderr
    run_dir = _run_dir(result)
    assert run_dir == repo / "outputs/residual-statistics-20261209-120000"
    assert (run_dir / "logs").is_dir()
    args = capture.read_text().splitlines()
    assert args[:6] == ["-p", "a800x_595", "-G", "1", "-o", str(run_dir / "logs/yhbatch.log")]
    assert args[6:] == [
        str(repo / "scripts/prepare_residual_statistics_yhbatch.sh"),
        "--config",
        str(repo / "custom config.yaml"),
        "--data-root",
        str(tmp_path / "data dir"),
        "--checkpoint",
        str(tmp_path / "deterministic.ckpt"),
        "--set",
        "data.window=4",
        "--force",
    ]


def test_explicit_environment_data_root_wins_over_env_file(tmp_path: Path) -> None:
    env_data = tmp_path / "env data"
    env_data.mkdir()
    result, _, capture = _run_wrapper(tmp_path, environment_data=True, env_file_data=env_data)
    assert result.returncode == 0, result.stderr
    args = capture.read_text().splitlines()
    assert args[args.index("--data-root") + 1] == str(tmp_path / "data dir")


def test_env_file_supplies_data_root_when_environment_is_unset(tmp_path: Path) -> None:
    env_data = tmp_path / "env data"
    env_data.mkdir()
    result, _, capture = _run_wrapper(tmp_path, environment_data=False, env_file_data=env_data)
    assert result.returncode == 0, result.stderr
    args = capture.read_text().splitlines()
    assert args[args.index("--data-root") + 1] == str(env_data)


def test_missing_data_or_checkpoint_does_not_submit(tmp_path: Path) -> None:
    result, _, capture = _run_wrapper(tmp_path / "data", "--data-root", str(tmp_path / "missing"))
    assert result.returncode == 2
    assert "data root is not a directory" in result.stderr
    assert not capture.exists()

    no_checkpoint = _run_wrapper(
        tmp_path / "checkpoint", "--checkpoint", str(tmp_path / "missing.ckpt")
    )
    assert no_checkpoint[0].returncode == 2
    assert "checkpoint is not a file" in no_checkpoint[0].stderr
    assert not no_checkpoint[2].exists()


def test_wrapper_rejects_missing_checkpoint_and_unsupported_options(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    scripts = repo / "scripts"
    scripts.mkdir()
    wrapper = scripts / WRAPPER.name
    shutil.copy2(WRAPPER, wrapper)
    wrapper.chmod(0o755)
    environment = os.environ.copy()
    data_root = tmp_path / "data"
    data_root.mkdir()
    environment["UVDOWNSCALER_DATA_ROOT"] = str(data_root)
    result = subprocess.run(
        [str(wrapper)], cwd=repo, env=environment, text=True, capture_output=True
    )
    assert result.returncode == 2
    assert "--checkpoint is required" in result.stderr
    result, _, capture = _run_wrapper(tmp_path / "unsupported", "--device", "cpu")
    assert result.returncode == 2
    assert "unsupported residual-statistics option" in result.stderr
    assert not capture.exists()


def test_wrapper_propagates_yhbatch_failure(tmp_path: Path) -> None:
    result, _, capture = _run_wrapper(tmp_path, yhbatch_status=17)
    assert result.returncode == 17
    assert capture.exists()
    assert "failed with exit code 17" in result.stderr


def test_wrapper_creates_distinct_directory_for_same_timestamp(tmp_path: Path) -> None:
    first, _, _ = _run_wrapper(tmp_path)
    second, _, _ = _run_wrapper(tmp_path)
    assert first.returncode == second.returncode == 0
    assert _run_dir(first) != _run_dir(second)
