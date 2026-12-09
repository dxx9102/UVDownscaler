from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).parents[1]
WRAPPER = ROOT / "scripts" / "submit_diffusion_yhbatch.sh"
MANAGED_KEYS = (
    "training.log_dir",
    "training.checkpoint_dir",
    "training.deterministic_checkpoint",
    "training.diffusion_checkpoint",
)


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
    explicit_environment: bool = True,
    env_file_value: str | None = None,
    cwd: Path | None = None,
    include_checkpoint: bool = True,
    yhbatch_status: int = 0,
) -> subprocess.CompletedProcess[str]:
    repo = tmp_path / "repo"
    scripts = repo / "scripts"
    scripts.mkdir(parents=True, exist_ok=True)
    wrapper = scripts / WRAPPER.name
    shutil.copy2(WRAPPER, wrapper)
    wrapper.chmod(0o755)
    if env_file_value is not None:
        (repo / ".env").write_text(f'export UVDOWNSCALER_DATA_ROOT="{env_file_value}"\n')

    data_root = tmp_path / "data"
    data_root.mkdir(exist_ok=True)
    checkpoint = tmp_path / "deterministic.ckpt"
    checkpoint.touch()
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
    environment["YHBATCH_STATUS"] = str(yhbatch_status)
    if explicit_environment:
        environment["UVDOWNSCALER_DATA_ROOT"] = str(data_root)
    else:
        environment.pop("UVDOWNSCALER_DATA_ROOT", None)
    wrapper_arguments = [str(wrapper)]
    if include_checkpoint:
        wrapper_arguments.extend(("--checkpoint", str(checkpoint)))
    wrapper_arguments.extend(arguments)
    return subprocess.run(
        wrapper_arguments,
        cwd=cwd or repo,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )


def test_wrapper_isolates_outputs_and_forwards_diffusion_inputs(tmp_path: Path) -> None:
    result = run_wrapper(tmp_path, "--set", "diffusion.max_epochs=12")

    assert result.returncode == 0, result.stderr
    run_dir = run_directory(result)
    assert run_dir.parent == tmp_path / "repo" / "outputs"
    assert (run_dir / "logs").is_dir()
    assert (run_dir / "checkpoints").is_dir()
    arguments = (tmp_path / "yhbatch.args").read_text().splitlines()
    assert arguments[:6] == ["-p", "a800x_595", "-G", "1", "-o", str(run_dir / "logs/yhbatch.log")]
    assert "diffusion.max_epochs=12" in arguments
    assert f"training.log_dir={run_dir}/logs" in arguments
    assert f"training.checkpoint_dir={run_dir}/checkpoints" in arguments
    assert f"training.deterministic_checkpoint={tmp_path}/deterministic.ckpt" in arguments
    assert f"training.diffusion_checkpoint={run_dir}/checkpoints/diffusion.ckpt" in arguments
    shutil.rmtree(run_dir)


def test_wrapper_requires_existing_deterministic_checkpoint(tmp_path: Path) -> None:
    result = run_wrapper(tmp_path, "--checkpoint", "missing.ckpt")

    assert result.returncode == 2
    assert "deterministic checkpoint is not a file" in result.stderr
    assert not (tmp_path / "yhbatch.args").exists()


def test_wrapper_requires_checkpoint_argument(tmp_path: Path) -> None:
    result = run_wrapper(tmp_path, include_checkpoint=False)

    assert result.returncode == 2
    assert "--checkpoint is required" in result.stderr
    assert not (tmp_path / "yhbatch.args").exists()


def test_wrapper_rejects_managed_overrides_without_submitting(tmp_path: Path) -> None:
    for key in MANAGED_KEYS:
        result = run_wrapper(tmp_path, "--set", f"{key}=/tmp/override")
        assert result.returncode == 2, key
        assert f"{key} is managed" in result.stderr
        assert not (tmp_path / "yhbatch.args").exists()


def test_wrapper_rejects_fixed_behavior_options_and_resume_set(tmp_path: Path) -> None:
    for arguments, expected in (
        (("--stage", "deterministic"), "unsupported diffusion submission option"),
        (("--data-root", "/tmp/data"), "unsupported diffusion submission option"),
        (("--set", "training.resume=/tmp/resume.ckpt"), "must be specified with --resume"),
        (("--set=training.resume=/tmp/resume.ckpt",), "must be specified with --resume"),
    ):
        result = run_wrapper(tmp_path, *arguments)
        assert result.returncode == 2
        assert expected in result.stderr
        assert not (tmp_path / "yhbatch.args").exists()


def test_wrapper_resolves_external_relative_config_and_resume(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    result = run_wrapper(
        tmp_path,
        "--config",
        "configs/custom.yaml",
        "--resume=resume.ckpt",
        cwd=outside,
    )

    assert result.returncode == 0, result.stderr
    arguments = (tmp_path / "yhbatch.args").read_text().splitlines()
    assert arguments[arguments.index("--config") + 1] == str(outside / "configs/custom.yaml")
    assert f"--resume={outside}/resume.ckpt" in arguments
    shutil.rmtree(run_directory(result))


def test_wrapper_loads_env_file_but_explicit_environment_wins(tmp_path: Path) -> None:
    env_data = tmp_path / "env-data"
    env_data.mkdir()
    from_file = run_wrapper(
        tmp_path / "file", explicit_environment=False, env_file_value=str(env_data)
    )
    assert from_file.returncode == 0, from_file.stderr
    assert (tmp_path / "file" / "yhbatch.env").read_text().strip() == str(env_data)

    explicit = run_wrapper(
        tmp_path / "explicit",
        explicit_environment=True,
        env_file_value=str(env_data),
    )
    assert explicit.returncode == 0, explicit.stderr
    assert (tmp_path / "explicit" / "yhbatch.env").read_text().strip() == str(
        tmp_path / "explicit" / "data"
    )
    shutil.rmtree(run_directory(from_file))
    shutil.rmtree(run_directory(explicit))


def test_wrapper_propagates_yhbatch_failure_status(tmp_path: Path) -> None:
    result = run_wrapper(tmp_path, yhbatch_status=17)

    assert result.returncode == 17
    assert "submission exit status: 17" in result.stdout


def test_wrapper_uses_distinct_directory_for_same_timestamp(tmp_path: Path) -> None:
    first = run_wrapper(tmp_path)
    second = run_wrapper(tmp_path)

    assert first.returncode == second.returncode == 0
    first_dir = run_directory(first)
    second_dir = run_directory(second)
    assert first_dir != second_dir
    shutil.rmtree(first_dir)
    shutil.rmtree(second_dir)
