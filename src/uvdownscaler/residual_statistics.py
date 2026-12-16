"""Persistent, provenance-checked cache for diffusion residual statistics."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from uvdownscaler.data import ResidualStatistics
from uvdownscaler.errors import DataValidationError
from uvdownscaler.portable_paths import PORTABLE_DATA_ROOT

RESIDUAL_STATISTICS_ALGORITHM_VERSION = "truth-minus-deterministic-population-v1"
_CACHE_SCHEMA_VERSION = 1
_PORTABLE_CACHE_SCHEMA_VERSION = 2


def sha256_file(path: str | Path) -> str:
    """Return the SHA256 digest of a file without loading it all into memory."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def residual_statistics_identity(
    *,
    deterministic_checkpoint: str | Path,
    data_root: str | Path,
    training_times: list[str],
    data_provenance: dict[str, Any],
) -> dict[str, Any]:
    """Build the stable identity for one deterministic model and train dataset."""

    checkpoint_path = Path(deterministic_checkpoint).expanduser().resolve()
    try:
        checkpoint_hash = sha256_file(checkpoint_path)
    except OSError as exc:
        raise DataValidationError(
            f"Cannot identify deterministic checkpoint {checkpoint_path}: {exc}"
        ) from exc
    return {
        "algorithm_version": RESIDUAL_STATISTICS_ALGORITHM_VERSION,
        "deterministic_checkpoint_sha256": checkpoint_hash,
        "data_root": str(Path(data_root).expanduser().resolve()),
        "training_times": training_times,
        "data_statistics_provenance": data_provenance,
    }


def residual_statistics_cache_path(directory: str | Path, identity: dict[str, Any]) -> Path:
    """Return the cache path derived from canonical identity JSON."""

    try:
        identity_json = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise DataValidationError(f"Residual statistics identity is not JSON-safe: {exc}") from exc
    identity_hash = hashlib.sha256(identity_json.encode("utf-8")).hexdigest()
    return Path(directory).expanduser() / f"residual_statistics-{identity_hash}.json"


def _persisted_cache_identity(identity: dict[str, Any]) -> dict[str, Any]:
    """Encode data-root provenance portably while retaining strict runtime identity."""

    persisted = dict(identity)
    if "data_root" in identity:
        persisted["data_root"] = PORTABLE_DATA_ROOT.as_posix()
        persisted["runtime_data_root_sha256"] = hashlib.sha256(
            str(identity["data_root"]).encode("utf-8")
        ).hexdigest()
    return persisted


def load_or_compute_residual_statistics(
    directory: str | Path,
    identity: dict[str, Any],
    compute: Callable[[], tuple[ResidualStatistics, int]],
    *,
    force: bool = False,
) -> tuple[ResidualStatistics, int, bool]:
    """Load a matching cache or compute and atomically save it under an exclusive lock.

    Returns ``(statistics, sample_count, reused_cache)``. Invalid existing cache
    files fail with an actionable ``force=True`` message.
    """

    destination_dir = Path(directory).expanduser()
    destination = residual_statistics_cache_path(destination_dir, identity)
    lock_path = destination.with_suffix(".lock")
    destination_dir.mkdir(parents=True, exist_ok=True)

    with lock_path.open("a+b") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        if destination.exists() and not force:
            try:
                payload = json.loads(destination.read_text(encoding="utf-8"))
                if not isinstance(payload, dict) or set(payload) != {
                    "schema_version",
                    "identity",
                    "statistics",
                    "cell_count",
                }:
                    raise ValueError("cache structure is invalid")
                schema_version = payload["schema_version"]
                if schema_version not in {_CACHE_SCHEMA_VERSION, _PORTABLE_CACHE_SCHEMA_VERSION}:
                    raise ValueError("unsupported cache schema")
                persisted_identity = payload["identity"]
                expected_identity = (
                    _persisted_cache_identity(identity)
                    if schema_version == _PORTABLE_CACHE_SCHEMA_VERSION
                    else identity
                )
                if persisted_identity != expected_identity:
                    raise ValueError("cache identity does not match current model/data")
                sample_count = payload["cell_count"]
                if (
                    isinstance(sample_count, bool)
                    or not isinstance(sample_count, int)
                    or sample_count <= 0
                ):
                    raise ValueError("cell_count must be a positive integer")
                raw_statistics = payload["statistics"]
                if not isinstance(raw_statistics, dict) or set(raw_statistics) != {
                    "u_mean",
                    "v_mean",
                    "sigma_data",
                }:
                    raise ValueError("statistics structure is invalid")
                statistics = ResidualStatistics.from_dict(raw_statistics)
            except (
                OSError,
                json.JSONDecodeError,
                KeyError,
                TypeError,
                ValueError,
                DataValidationError,
            ) as exc:
                raise DataValidationError(
                    f"Invalid residual statistics cache {destination}: {exc}. "
                    "Recompute with `uvdownscaler prepare-residual-statistics "
                    "--checkpoint <deterministic.ckpt> --force`."
                ) from exc
            return statistics, sample_count, True

        statistics, sample_count = compute()
        if isinstance(sample_count, bool) or not isinstance(sample_count, int) or sample_count <= 0:
            raise DataValidationError("Computed residual cell_count must be a positive integer.")
        try:
            validated = ResidualStatistics.from_dict(statistics.to_dict())
        except (AttributeError, DataValidationError) as exc:
            raise DataValidationError(f"Computed residual statistics are invalid: {exc}") from exc
        persisted_identity = _persisted_cache_identity(identity)
        schema_version = (
            _PORTABLE_CACHE_SCHEMA_VERSION if "data_root" in identity else _CACHE_SCHEMA_VERSION
        )
        payload = {
            "schema_version": schema_version,
            "identity": persisted_identity,
            "statistics": validated.to_dict(),
            "cell_count": sample_count,
        }
        fd, temporary_name = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination_dir)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_name, destination)
            directory_fd = os.open(destination_dir, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except Exception:
            with contextlib.suppress(OSError):
                os.unlink(temporary_name)
            raise
        return validated, sample_count, False


def residual_statistics_match(
    expected_identity: dict[str, Any],
    expected_statistics: ResidualStatistics,
    checkpoint: dict[str, Any],
) -> None:
    """Require a Lightning resume checkpoint to carry matching residual controls."""

    identity = checkpoint.get("residual_statistics_identity")
    statistics = checkpoint.get("residual_statistics")
    if identity is None or statistics is None:
        raise DataValidationError(
            "Diffusion Lightning checkpoint is missing residual statistics identity or values; "
            "resume from a checkpoint saved with residual-statistics cache support."
        )
    if identity != expected_identity:
        raise DataValidationError(
            "Diffusion Lightning checkpoint residual statistics identity does not match "
            "the current deterministic checkpoint and training data."
        )
    try:
        loaded_statistics = ResidualStatistics.from_dict(statistics)
    except (TypeError, DataValidationError) as exc:
        raise DataValidationError(
            f"Diffusion Lightning checkpoint contains invalid residual statistics: {exc}"
        ) from exc
    if loaded_statistics != expected_statistics:
        raise DataValidationError(
            "Diffusion Lightning checkpoint residual statistics values differ from the "
            "current cache. Recompute/resume with a matching cache."
        )
