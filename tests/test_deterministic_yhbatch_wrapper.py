from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).parents[1]
WRAPPER = ROOT / "scripts" / "submit_deterministic_yhbatch.sh"


def run_directory(result: subprocess.CompletedProcess[str]) -> Path:
    return Path(
        next(
            line.split(": ", 1)[1]
            for line in result.stdout.splitlines()
            if line.startswith("run directory:")
        )
    )


def run_wrapper(
    tmp_path: Path,
    *arguments: str,
    data_root: Path | None = None,
    cwd: Path | None = None,
    explicit_environment: bool = True,
    env_file_value: str | None = None,
) -> subprocess.CompletedProcess[str]:
    isolated_root = tmp_path / "repo"
    isolated_scripts = isolated_root / "scripts"
    isolated_scripts.mkdir(parents=True, exist_ok=True)
    isolated_wrapper = isolated_scripts / WRAPPER.name
    shutil.copy2(WRAPPER, isolated_wrapper)
    isolated_wrapper.chmod(0o755)
    if env_file_value is not None:
        (isolated_root / ".env").write_text(f'export UVDOWNSCALER_DATA_ROOT="{env_file_value}"\n')

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir(exist_ok=True)
    capture = tmp_path / "yhbatch.args"
    environment_capture = tmp_path / "yhbatch.env"
    fake_yhbatch = fake_bin / "yhbatch"
    fake_yhbatch.write_text(
        "#!/usr/bin/env bash\n"
        'printf \'%s\\n\' "$@" > "$CAPTURE"\n'
        'printf \'%s\\n\' "$UVDOWNSCALER_DATA_ROOT" > "$ENV_CAPTURE"\n'
        'exit "${YHBATCH_STATUS:-0}"\n'
    )
    fake_yhbatch.chmod(0o755)
    fake_date = fake_bin / "date"
    fake_date.write_text("#!/usr/bin/env bash\nprintf '%s\\n' 20261201-120000\n")
    fake_date.chmod(0o755)
    environment = os.environ.copy()
    environment["PATH"] = f"{fake_bin}:{environment['PATH']}"
    environment["CAPTURE"] = str(capture)
    environment["ENV_CAPTURE"] = str(environment_capture)
    process_cwd = cwd or isolated_root
    selected_data_root = data_root or tmp_path / "data"
    if explicit_environment:
        environment["UVDOWNSCALER_DATA_ROOT"] = str(selected_data_root)
    else:
        environment.pop("UVDOWNSCALER_DATA_ROOT", None)
    data_path = (
        selected_data_root if selected_data_root.is_absolute() else process_cwd / selected_data_root
    )
    data_path.mkdir(parents=True, exist_ok=True)
    return subprocess.run(
        [str(isolated_wrapper), *arguments],
        cwd=process_cwd,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )


def test_wrapper_isolates_paths_and_forwards_arguments(tmp_path: Path) -> None:
    result = run_wrapper(tmp_path, "--set", "data.batch_size=2", "--config", "configs/custom.yaml")

    assert result.returncode == 0, result.stderr
    assert "submission exit status: 0" in result.stdout
    run_dir = run_directory(result)
    assert run_dir.parent == tmp_path / "repo" / "outputs"
    assert (run_dir / "logs").is_dir()
    assert (run_dir / "checkpoints").is_dir()
    arguments = (tmp_path / "yhbatch.args").read_text().splitlines()
    assert arguments[:6] == ["-p", "a800x_595", "-G", "1", "-o", str(run_dir / "logs/yhbatch.log")]
    assert "data.batch_size=2" in arguments
    assert "training.log_dir=" + str(run_dir / "logs") in arguments
    assert "training.checkpoint_dir=" + str(run_dir / "checkpoints") in arguments
    assert (
        "training.deterministic_checkpoint=" + str(run_dir / "checkpoints/deterministic.ckpt")
        in arguments
    )
    assert "--config" in arguments
    assert "configs/custom.yaml" in arguments
    shutil.rmtree(run_dir)


def test_wrapper_rejects_missing_data_root_and_managed_overrides(tmp_path: Path) -> None:
    missing = run_wrapper(
        tmp_path,
        explicit_environment=False,
        data_root=tmp_path / "unused-data",
    )
    assert missing.returncode == 2
    assert "UVDOWNSCALER_DATA_ROOT" in missing.stderr

    conflict = run_wrapper(tmp_path, "--set=training.log_dir=/tmp/override")
    assert conflict.returncode == 2
    assert "managed by" in conflict.stderr

    separator = run_wrapper(tmp_path, "--")
    assert separator.returncode == 2
    assert "-- is not supported" in separator.stderr


def test_wrapper_uses_distinct_directory_on_same_second(tmp_path: Path) -> None:
    first = run_wrapper(tmp_path)
    second = run_wrapper(tmp_path)

    assert first.returncode == second.returncode == 0
    first_dir = run_directory(first)
    second_dir = run_directory(second)
    assert first_dir != second_dir

    shutil.rmtree(first_dir)
    shutil.rmtree(second_dir)


def test_wrapper_resolves_relative_data_root_before_submission(tmp_path: Path) -> None:
    outside_directory = tmp_path / "outside"
    outside_directory.mkdir()
    result = run_wrapper(
        tmp_path,
        data_root=Path("input-data"),
        cwd=outside_directory,
    )

    assert result.returncode == 0, result.stderr
    assert (tmp_path / "yhbatch.env").read_text().strip() == str(outside_directory / "input-data")
    shutil.rmtree(run_directory(result))


def test_wrapper_loads_project_env_when_environment_is_unset(tmp_path: Path) -> None:
    data_root = tmp_path / "data with spaces"
    data_root.mkdir()
    result = run_wrapper(
        tmp_path,
        explicit_environment=False,
        env_file_value=str(data_root),
    )

    assert result.returncode == 0, result.stderr
    assert (tmp_path / "yhbatch.env").read_text().strip() == str(data_root)
    shutil.rmtree(run_directory(result))


def test_explicit_environment_overrides_project_env(tmp_path: Path) -> None:
    env_file_root = tmp_path / "from-env-file"
    explicit_root = tmp_path / "explicit-root"
    result = run_wrapper(
        tmp_path,
        data_root=explicit_root,
        env_file_value=str(env_file_root),
    )

    assert result.returncode == 0, result.stderr
    assert (tmp_path / "yhbatch.env").read_text().strip() == str(explicit_root)
    shutil.rmtree(run_directory(result))
