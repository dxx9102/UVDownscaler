from __future__ import annotations

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).parents[1]
WRAPPER = ROOT / "scripts" / "prepare_training_data_yhbatch.sh"
ENVIRONMENT = "/XYFS02/HDD_POOL/cmafj_klli/cmafj_klli_1/dx/envs/uvdownscaler/bin/activate"


def run_wrapper(
    tmp_path: Path, *arguments: str, data_root: Path
) -> subprocess.CompletedProcess[str]:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir(exist_ok=True)
    fake_environment = tmp_path / "fake-activate.sh"
    fake_environment.write_text('export PATH="$FAKE_BIN:$PATH"\n')
    isolated_root = tmp_path / "project"
    isolated_scripts = isolated_root / "scripts"
    isolated_scripts.mkdir(parents=True, exist_ok=True)
    isolated_wrapper = isolated_scripts / WRAPPER.name
    script = WRAPPER.read_text(encoding="utf-8")
    script = script.replace(f"cd {ROOT}", 'cd "$(dirname "${BASH_SOURCE[0]}")/.."').replace(
        f"source {ENVIRONMENT}", 'source "$FAKE_ACTIVATE"'
    )
    isolated_wrapper.write_text(script, encoding="utf-8")
    isolated_wrapper.chmod(0o755)
    calls = tmp_path / "calls.txt"
    fake_cli = fake_bin / "uvdownscaler"
    fake_cli.write_text(
        "#!/usr/bin/env bash\n"
        'printf "CALL\\n" >> "$CALLS"\n'
        'printf "<%s>\\n" "$@" >> "$CALLS"\n'
        'if [[ "$1" == inspect-data ]]; then\n'
        "  while (($#)); do\n"
        '    if [[ "$1" == --output ]]; then touch "$2"; break; fi\n'
        "    shift\n"
        "  done\n"
        "fi\n"
    )
    fake_cli.chmod(0o755)
    environment = os.environ.copy()
    environment["PATH"] = f"{fake_bin}:{environment['PATH']}"
    environment["FAKE_BIN"] = str(fake_bin)
    environment["FAKE_ACTIVATE"] = str(fake_environment)
    environment["CALLS"] = str(calls)
    environment["UVDOWNSCALER_DATA_ROOT"] = str(data_root)
    environment.pop("PYTHONPATH", None)
    data_root.mkdir(parents=True, exist_ok=True)
    return subprocess.run(
        [str(isolated_wrapper), *arguments],
        cwd=tmp_path,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )


def test_wrapper_inspects_then_prepares_without_submitting(tmp_path: Path) -> None:
    data_root = tmp_path / "data root"
    report = tmp_path / "reports" / "inspection.json"
    result = run_wrapper(tmp_path, "--report", str(report), data_root=data_root)

    assert result.returncode == 0, result.stderr
    assert report.is_file()
    calls = (tmp_path / "calls.txt").read_text().splitlines()
    assert calls[0] == "CALL"
    assert "<inspect-data>" in calls
    assert "<--output>" in calls
    assert "<prepare-statistics>" in calls
    assert calls.index("<inspect-data>") < calls.index("<prepare-statistics>")
    assert f"<--data-root>\n<{data_root}>" in "\n".join(calls)
    assert "--force" not in calls
    assert "Review the report" in result.stdout


def test_training_wrapper_targets_current_checkout() -> None:
    script = (ROOT / "scripts" / "train_deterministic_yhbatch.sh").read_text()
    assert f"cd {ROOT}" in script
    assert 'export PYTHONPATH="$project_dir/src' in script


def test_wrapper_passes_force_only_to_statistics_and_rejects_overwrite(
    tmp_path: Path,
) -> None:
    data_root = tmp_path / "data"
    report = tmp_path / "inspection.json"
    report.write_text("existing")
    result = run_wrapper(tmp_path, "--force", "--report", str(report), data_root=data_root)

    assert result.returncode == 2
    assert "refusing to overwrite" in result.stderr
    assert not (tmp_path / "calls.txt").exists()

    report.unlink()
    result = run_wrapper(tmp_path, "--force", "--report", str(report), data_root=data_root)
    assert result.returncode == 0, result.stderr
    calls = (tmp_path / "calls.txt").read_text().splitlines()
    statistics_call = calls[calls.index("<prepare-statistics>") :]
    assert "<--force>" in statistics_call
    inspect_call = calls[: calls.index("<prepare-statistics>")]
    assert "<--force>" not in inspect_call
