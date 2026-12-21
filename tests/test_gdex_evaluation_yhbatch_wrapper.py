from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
SUBMIT = ROOT / "scripts" / "submit_gdex_evaluation_yhbatch.sh"
JOB = ROOT / "scripts" / "evaluate_gdex_yhbatch.sh"


def run_wrapper(
    tmp_path: Path,
    *arguments: str,
    yhbatch_status: int = 0,
    include_required: bool = True,
    config_file: str | None = None,
    invocation_dir: Path | None = None,
    use_dotenv: bool = False,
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

    working_dir = repo if invocation_dir is None else invocation_dir
    working_dir.mkdir(parents=True, exist_ok=True)
    if config_file is not None:
        custom_config = working_dir / config_file
        custom_config.parent.mkdir(parents=True, exist_ok=True)
        custom_config.write_text("{}\n", encoding="utf-8")

    data = tmp_path / "data root"
    data.mkdir()
    deterministic = tmp_path / "deterministic checkpoint.ckpt"
    diffusion = tmp_path / "diffusion checkpoint.ckpt"
    gdex = tmp_path / "GDEX truth.nc"
    mask = tmp_path / "mask file.nc"
    for path in (deterministic, diffusion, gdex, mask):
        path.touch()
    if use_dotenv:
        (repo / ".env").write_text(f"export UVDOWNSCALER_DATA_ROOT='{data}'\n", encoding="utf-8")

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    capture = tmp_path / "yhbatch.args"
    data_capture = tmp_path / "yhbatch.data-root"
    fake_yhbatch = fake_bin / "yhbatch"
    fake_yhbatch.write_text(
        "#!/usr/bin/env bash\n"
        'printf \'%s\\n\' "$@" > "$CAPTURE"\n'
        'printf \'%s\' "${UVDOWNSCALER_DATA_ROOT:-}" > "$DATA_CAPTURE"\n'
        'exit "$YHBATCH_STATUS"\n',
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
        DATA_CAPTURE=str(data_capture),
        YHBATCH_STATUS=str(yhbatch_status),
    )
    if use_dotenv:
        environment.pop("UVDOWNSCALER_DATA_ROOT", None)
    else:
        environment["UVDOWNSCALER_DATA_ROOT"] = str(data)

    command = [str(scripts / SUBMIT.name)]
    if include_required:
        command.extend(
            [
                "--deterministic-checkpoint",
                str(deterministic),
                "--diffusion-checkpoint",
                str(diffusion),
                "--gdex-file",
                str(gdex),
                "--mask-file",
                str(mask),
                "--start",
                "2023-11-01",
                "--end",
                "2024-03-01",
            ]
        )
    command.extend(arguments)
    result = subprocess.run(
        command,
        cwd=working_dir,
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
        "gdex": gdex,
        "mask": mask,
        "capture": capture,
        "data_capture": data_capture,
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
    assert run_dir == paths["repo"] / "reports" / "gdex-evaluation-20261210-120000"
    assert (run_dir / "logs").is_dir()
    assert paths["data_capture"].read_text(encoding="utf-8") == str(paths["data"])
    arguments = paths["capture"].read_text(encoding="utf-8").splitlines()
    assert arguments[:6] == [
        "-p",
        "a800x_595",
        "-G",
        "1",
        "-o",
        str(run_dir / "logs/yhbatch.log"),
    ]
    assert arguments[6] == str(paths["repo"] / "scripts/evaluate_gdex_yhbatch.sh")
    assert arguments[arguments.index("--deterministic-checkpoint") + 1] == str(
        paths["deterministic"]
    )
    assert arguments[arguments.index("--diffusion-checkpoint") + 1] == str(paths["diffusion"])
    assert arguments[arguments.index("--gdex-file") + 1] == str(paths["gdex"])
    assert arguments[arguments.index("--mask-file") + 1] == str(paths["mask"])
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


def test_submit_wrapper_uses_suffix_when_timestamped_directory_exists(
    tmp_path: Path,
) -> None:
    existing = tmp_path / "repo" / "reports" / "gdex-evaluation-20261210-120000"
    existing.mkdir(parents=True)

    result, paths = run_wrapper(tmp_path)

    assert result.returncode == 0, result.stderr
    assert "run directory: " + str(existing) + "-1" in result.stdout
    assert not (existing / "logs").exists()
    arguments = paths["capture"].read_text(encoding="utf-8").splitlines()
    assert arguments[arguments.index("--output-dir") + 1] == str(existing) + "-1"


def test_submit_wrapper_resolves_relative_inputs_from_invocation_directory(
    tmp_path: Path,
) -> None:
    invocation = tmp_path / "invocation working"
    invocation.mkdir()
    for name in ("deterministic.ckpt", "diffusion.ckpt", "truth.nc", "mask.nc"):
        (invocation / name).touch()
    (invocation / "configs").mkdir()
    (invocation / "configs/custom.yaml").write_text("{}\n", encoding="utf-8")

    result, paths = run_wrapper(
        tmp_path,
        "--config",
        "configs/custom.yaml",
        "--deterministic-checkpoint",
        "deterministic.ckpt",
        "--diffusion-checkpoint",
        "diffusion.ckpt",
        "--gdex-file",
        "truth.nc",
        "--mask-file",
        "mask.nc",
        invocation_dir=invocation,
    )

    assert result.returncode == 0, result.stderr
    arguments = paths["capture"].read_text(encoding="utf-8").splitlines()
    assert arguments[arguments.index("--config") + 1] == str(invocation / "configs/custom.yaml")
    assert arguments[arguments.index("--gdex-file") + 1] == str(invocation / "truth.nc")
    assert arguments[arguments.index("--mask-file") + 1] == str(invocation / "mask.nc")


def test_submit_wrapper_loads_data_root_from_trusted_dotenv(tmp_path: Path) -> None:
    result, paths = run_wrapper(tmp_path, use_dotenv=True)

    assert result.returncode == 0, result.stderr
    assert paths["data_capture"].read_text(encoding="utf-8") == str(paths["data"])


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (("--output-dir", "reports/custom"), "--output-dir is managed by the wrapper"),
        (("--stage=deterministic",), "--stage is fixed by the wrapper"),
        (("--split", "test"), "--split is fixed by the wrapper"),
        (("--device=cpu",), "--device is fixed by the wrapper"),
        (("--data-root", "/tmp/other"), "--data-root is fixed by the wrapper"),
        (("--set", "data.root=/tmp/other"), "data.root is fixed by the wrapper"),
        (("--limit=0",), "positive integer"),
        (("--unexpected", "value"), "unsupported GDEX evaluation option"),
    ],
)
def test_submit_wrapper_rejects_managed_or_invalid_options(
    tmp_path: Path, arguments: tuple[str, ...], message: str
) -> None:
    result, _ = run_wrapper(tmp_path, *arguments)
    assert result.returncode == 2
    assert message in result.stderr


def test_submit_wrapper_requires_all_inputs(tmp_path: Path) -> None:
    result, _ = run_wrapper(tmp_path, include_required=False)
    assert result.returncode == 2
    assert "checkpoints, GDEX file, mask file, --start, and --end are required" in result.stderr


@pytest.mark.parametrize(
    ("option", "label"),
    [
        ("--gdex-file", "GDEX file"),
        ("--mask-file", "mask file"),
        ("--deterministic-checkpoint", "deterministic checkpoint"),
        ("--diffusion-checkpoint", "diffusion checkpoint"),
    ],
)
def test_submit_wrapper_rejects_missing_input_file(tmp_path: Path, option: str, label: str) -> None:
    result, _ = run_wrapper(tmp_path, option, str(tmp_path / "missing file"))
    assert result.returncode == 2
    assert f"{label} is not a file" in result.stderr


def test_submit_wrapper_fails_without_data_root(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    scripts = repo / "scripts"
    scripts.mkdir(parents=True)
    shutil.copy2(SUBMIT, scripts / SUBMIT.name)
    (scripts / SUBMIT.name).chmod(0o755)
    environment = os.environ.copy()
    environment.pop("UVDOWNSCALER_DATA_ROOT", None)

    result = subprocess.run(
        [str(scripts / SUBMIT.name)],
        cwd=repo,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 2
    assert "UVDOWNSCALER_DATA_ROOT must point to a directory" in result.stderr


def test_submit_wrapper_returns_yhbatch_failure_status(tmp_path: Path) -> None:
    result, _ = run_wrapper(tmp_path, yhbatch_status=17)
    assert result.returncode == 17
    assert "submission exit status: 17" in result.stdout


def _write_fake_cli(tmp_path: Path, status: int) -> tuple[Path, Path]:
    fake_cli = tmp_path / "fake-uvdownscaler"
    fake_cli.write_text(
        '#!/usr/bin/env bash\nprintf \'%s\\n\' "$@" > "$FAKE_CAPTURE"\nexit "$FAKE_STATUS"\n',
        encoding="utf-8",
    )
    fake_cli.chmod(0o755)
    capture = tmp_path / "job.args"
    return fake_cli, capture


def _job_script_for_test(
    tmp_path: Path,
    fake_cli: Path,
    *,
    use_dotenv_repo: Path | None = None,
) -> Path:
    job_text = JOB.read_text(encoding="utf-8")
    job_text = job_text.replace(
        "  uvdownscaler evaluate-gdex \\\n",
        f'  "{fake_cli}" evaluate-gdex \\\n',
    )
    assert str(fake_cli) in job_text
    if use_dotenv_repo is not None:
        original_cd = "cd /XYFS02/HDD_POOL/cmafj_klli/cmafj_klli_1/dx/UVDownscaler_main"
        assert original_cd in job_text
        job_text = job_text.replace(original_cd, f'cd "{use_dotenv_repo}"')
    job = tmp_path / "evaluate-gdex-job.sh"
    job.write_text(job_text, encoding="utf-8")
    job.chmod(0o755)
    return job


def run_job_with_fake_cli(
    tmp_path: Path,
    status: int,
    *extra_arguments: str,
    include_required: bool = True,
    use_dotenv: bool = False,
) -> tuple[subprocess.CompletedProcess[str], Path]:
    data = tmp_path / "data root"
    data.mkdir()
    deterministic = tmp_path / "deterministic checkpoint.ckpt"
    diffusion = tmp_path / "diffusion checkpoint.ckpt"
    gdex = tmp_path / "GDEX truth.nc"
    mask = tmp_path / "mask file.nc"
    for path in (deterministic, diffusion, gdex, mask):
        path.touch()
    report = tmp_path / "report output"
    fake_cli, capture = _write_fake_cli(tmp_path, status)

    dotenv_repo: Path | None = None
    if use_dotenv:
        dotenv_repo = tmp_path / "dotenv-repo"
        (dotenv_repo / "configs").mkdir(parents=True)
        (dotenv_repo / "configs/default.yaml").write_text("{}\n", encoding="utf-8")
        (dotenv_repo / ".env").write_text(
            f"export UVDOWNSCALER_DATA_ROOT='{data}'\n", encoding="utf-8"
        )
    job = _job_script_for_test(tmp_path, fake_cli, use_dotenv_repo=dotenv_repo)

    environment = os.environ.copy()
    environment.update(FAKE_CAPTURE=str(capture), FAKE_STATUS=str(status))
    if use_dotenv:
        environment.pop("UVDOWNSCALER_DATA_ROOT", None)
    else:
        environment["UVDOWNSCALER_DATA_ROOT"] = str(data)
    command = [str(job)]
    if include_required:
        command.extend(
            [
                "--deterministic-checkpoint",
                str(deterministic),
                "--diffusion-checkpoint",
                str(diffusion),
                "--gdex-file",
                str(gdex),
                "--mask-file",
                str(mask),
                "--start",
                "2023-11-01",
                "--end",
                "2024-03-01",
                "--output-dir",
                str(report),
            ]
        )
    command.extend(extra_arguments)
    result = subprocess.run(
        command,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    return result, capture


def test_job_activates_environment_and_fixes_working_directory() -> None:
    text = JOB.read_text(encoding="utf-8")
    activation = "source /XYFS02/HDD_POOL/cmafj_klli/cmafj_klli_1/dx/envs/uvdownscaler/bin/activate"
    assert text.startswith("#!/usr/bin/env bash\n")
    assert "\ncd /XYFS02/HDD_POOL/cmafj_klli/cmafj_klli_1/dx/UVDownscaler_main\n" in text
    assert text.index(activation) < text.index("\nset -u\n")


def test_job_records_time_and_forwards_arguments_on_success(tmp_path: Path) -> None:
    result, capture = run_job_with_fake_cli(
        tmp_path,
        0,
        "--limit",
        "2",
        "--set",
        "diffusion.member_chunk_size=4",
    )
    assert result.returncode == 0, result.stderr
    timing = (tmp_path / "report output" / "logs" / "timing.txt").read_text(encoding="utf-8")
    assert "elapsed_seconds=" in timing
    assert "user_seconds=" in timing
    assert "system_seconds=" in timing
    assert "max_rss_kb=" in timing
    arguments = capture.read_text(encoding="utf-8").splitlines()
    assert arguments[:6] == [
        "evaluate-gdex",
        "--config",
        "configs/default.yaml",
        "--data-root",
        str(tmp_path / "data root"),
        "--deterministic-checkpoint",
    ]
    assert arguments[arguments.index("--diffusion-checkpoint") + 1] == str(
        tmp_path / "diffusion checkpoint.ckpt"
    )
    assert arguments[arguments.index("--gdex-file") + 1] == str(tmp_path / "GDEX truth.nc")
    assert arguments[arguments.index("--mask-file") + 1] == str(tmp_path / "mask file.nc")
    assert arguments[arguments.index("--start") + 1] == "2023-11-01"
    assert arguments[arguments.index("--end") + 1] == "2024-03-01"
    assert arguments[arguments.index("--output-dir") + 1] == str(tmp_path / "report output")
    assert arguments[arguments.index("--device") + 1] == "cuda"
    assert arguments[-4:] == [
        "--limit",
        "2",
        "--set",
        "diffusion.member_chunk_size=4",
    ]


def test_job_loads_data_root_from_trusted_dotenv(tmp_path: Path) -> None:
    result, capture = run_job_with_fake_cli(tmp_path, 0, use_dotenv=True)
    assert result.returncode == 0, result.stderr
    arguments = capture.read_text(encoding="utf-8").splitlines()
    assert arguments[arguments.index("--data-root") + 1] == str(tmp_path / "data root")


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (("--stage", "deterministic"), "--stage is fixed by this job"),
        (("--split=test",), "--split is fixed by this job"),
        (("--device", "cpu"), "--device is fixed by this job"),
        (("--data-root", "/tmp/other"), "--data-root is fixed by this job"),
        (("--set", "data.root=/tmp/other"), "data.root is fixed by this job"),
        (("--limit=0",), "positive integer"),
        (("--unexpected", "value"), "unsupported GDEX evaluation option"),
    ],
)
def test_job_rejects_managed_or_invalid_options(
    tmp_path: Path, arguments: tuple[str, ...], message: str
) -> None:
    result, capture = run_job_with_fake_cli(tmp_path, 0, *arguments)
    assert result.returncode == 2
    assert message in result.stderr
    assert not capture.exists()


def test_job_requires_all_inputs(tmp_path: Path) -> None:
    result, capture = run_job_with_fake_cli(tmp_path, 0, include_required=False)
    assert result.returncode == 2
    assert (
        "checkpoints, GDEX file, mask file, --start, --end, and --output-dir are required"
        in result.stderr
    )
    assert not capture.exists()


def test_job_preserves_cli_failure_status_and_time_output(tmp_path: Path) -> None:
    result, _ = run_job_with_fake_cli(tmp_path, 17)
    assert result.returncode == 17
    assert "Command exited with non-zero status 17" in result.stdout
    timing = (tmp_path / "report output" / "logs" / "timing.txt").read_text(encoding="utf-8")
    assert "elapsed_seconds=" in timing
