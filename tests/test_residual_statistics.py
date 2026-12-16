from __future__ import annotations

import json
import multiprocessing
import re
import time
from pathlib import Path

import pytest
import torch

from uvdownscaler import training
from uvdownscaler.data import (
    ResidualStatistics,
    TerrainStatistics,
    TrainingStatistics,
    WindStatistics,
)
from uvdownscaler.errors import ConfigurationError, DataValidationError
from uvdownscaler.residual_statistics import (
    load_or_compute_residual_statistics,
    residual_statistics_cache_path,
    residual_statistics_identity,
    residual_statistics_match,
)


def test_residual_statistics_cache_computes_then_reuses(tmp_path: Path) -> None:
    calls = 0

    def compute() -> tuple[ResidualStatistics, int]:
        nonlocal calls
        calls += 1
        return ResidualStatistics(0.25, -0.5, 2.0), 144

    identity = {"model": "abc", "training_times": ["2022-01-01T00:00:00"]}
    first = load_or_compute_residual_statistics(tmp_path, identity, compute)
    second = load_or_compute_residual_statistics(tmp_path, identity, compute)

    assert first == (ResidualStatistics(0.25, -0.5, 2.0), 144, False)
    assert second == (ResidualStatistics(0.25, -0.5, 2.0), 144, True)
    assert calls == 1
    cache_path = residual_statistics_cache_path(tmp_path, identity)
    payload = json.loads(cache_path.read_text())
    assert payload["cell_count"] == 144
    assert payload["identity"] == identity


def test_residual_statistics_cache_rejects_identity_mismatch(tmp_path: Path) -> None:
    def compute() -> tuple[ResidualStatistics, int]:
        return ResidualStatistics(0.0, 0.0, 1.0), 10

    old_identity = {"model": "old"}
    load_or_compute_residual_statistics(tmp_path, old_identity, compute)
    cache_path = residual_statistics_cache_path(tmp_path, old_identity)
    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    payload["identity"] = {"model": "tampered"}
    cache_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(
        DataValidationError,
        match=re.escape("prepare-residual-statistics --checkpoint <deterministic.ckpt> --force"),
    ):
        load_or_compute_residual_statistics(tmp_path, old_identity, compute)


def test_residual_statistics_cache_force_replaces_corrupt_cache(tmp_path: Path) -> None:
    identity = {"model": "abc", "data_root": str(tmp_path / "dataset")}
    cache = residual_statistics_cache_path(tmp_path, identity)
    cache.write_text("not json", encoding="utf-8")
    calls = 0

    def compute() -> tuple[ResidualStatistics, int]:
        nonlocal calls
        calls += 1
        return ResidualStatistics(1.0, 2.0, 3.0), 12

    result = load_or_compute_residual_statistics(tmp_path, identity, compute, force=True)
    assert result == (ResidualStatistics(1.0, 2.0, 3.0), 12, False)
    assert calls == 1
    written = json.loads(cache.read_text(encoding="utf-8"))
    assert written["statistics"]["sigma_data"] == 3.0
    assert written["schema_version"] == 2
    assert written["identity"]["data_root"] == "data/uv10"
    assert written["identity"]["runtime_data_root_sha256"]


def test_portable_cache_rejects_payload_renamed_from_another_data_root(tmp_path: Path) -> None:
    identity_a = {"model": "same", "data_root": str(tmp_path / "data-a")}
    identity_b = {"model": "same", "data_root": str(tmp_path / "data-b")}

    def compute() -> tuple[ResidualStatistics, int]:
        return ResidualStatistics(0.0, 0.0, 1.0), 10

    load_or_compute_residual_statistics(tmp_path, identity_a, compute)
    payload = json.loads(residual_statistics_cache_path(tmp_path, identity_a).read_text())
    residual_statistics_cache_path(tmp_path, identity_b).write_text(json.dumps(payload))
    with pytest.raises(DataValidationError, match="identity does not match"):
        load_or_compute_residual_statistics(tmp_path, identity_b, compute)


def test_distinct_identities_coexist_and_checkpoint_location_is_not_identity(
    tmp_path: Path,
) -> None:
    checkpoint_a = tmp_path / "first" / "deterministic.ckpt"
    checkpoint_b = tmp_path / "moved" / "deterministic.ckpt"
    checkpoint_a.parent.mkdir()
    checkpoint_b.parent.mkdir()
    checkpoint_a.write_bytes(b"same checkpoint bytes")
    checkpoint_b.write_bytes(b"same checkpoint bytes")

    identity_a = residual_statistics_identity(
        deterministic_checkpoint=checkpoint_a,
        data_root=tmp_path / "data",
        training_times=["2022-01-01T00:00:00"],
        data_provenance={"files": [{"size": 1}]},
    )
    identity_moved = residual_statistics_identity(
        deterministic_checkpoint=checkpoint_b,
        data_root=tmp_path / "data",
        training_times=["2022-01-01T00:00:00"],
        data_provenance={"files": [{"size": 1}]},
    )
    identity_other_model = {**identity_a, "deterministic_checkpoint_sha256": "different"}
    assert identity_a == identity_moved
    assert residual_statistics_cache_path(tmp_path, identity_a) == residual_statistics_cache_path(
        tmp_path, identity_moved
    )
    assert residual_statistics_cache_path(tmp_path, identity_a) != residual_statistics_cache_path(
        tmp_path, identity_other_model
    )

    def compute() -> tuple[ResidualStatistics, int]:
        return ResidualStatistics(0.0, 0.0, 1.0), 10

    load_or_compute_residual_statistics(tmp_path, identity_a, compute)
    load_or_compute_residual_statistics(tmp_path, identity_other_model, compute)
    assert len(list(tmp_path.glob("residual_statistics-*.json"))) == 2


def _concurrent_cache_worker(directory: str, identity: dict[str, str], count: object) -> None:
    def compute() -> tuple[ResidualStatistics, int]:
        with count.get_lock():  # type: ignore[attr-defined]
            count.value += 1  # type: ignore[attr-defined]
        time.sleep(0.2)
        return ResidualStatistics(0.0, 0.0, 1.0), 10

    load_or_compute_residual_statistics(directory, identity, compute)


def test_residual_statistics_lock_allows_only_one_concurrent_compute(tmp_path: Path) -> None:
    context = multiprocessing.get_context("fork")
    count = context.Value("i", 0)
    identity = {"model": "same"}
    processes = [
        context.Process(target=_concurrent_cache_worker, args=(str(tmp_path), identity, count))
        for _ in range(2)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=10)
        assert process.exitcode == 0
    assert count.value == 1


def test_prepare_reuses_cache_without_constructing_train_dataset(
    tmp_path: Path, project_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    from uvdownscaler.data import NetCDFCatalog
    from uvdownscaler.models.deterministic import DeterministicUNet

    checkpoint = tmp_path / "deterministic.ckpt"
    checkpoint.write_bytes(b"checkpoint")
    project_config.training.deterministic_checkpoint = str(checkpoint)
    project_config.diffusion.residual_statistics_dir = str(tmp_path / "cache")
    statistics = TrainingStatistics(
        input_wind=WindStatistics(1.0, 2.0, 3.0, 4.0),
        target_wind=WindStatistics(5.0, 2.0, 6.0, 3.0),
        terrain=TerrainStatistics(0.0, 1.0),
    )
    catalog = NetCDFCatalog(project_config)
    identity = residual_statistics_identity(
        deterministic_checkpoint=checkpoint,
        data_root=catalog.root,
        training_times=[str(value) for value in catalog.times_for_split("train")],
        data_provenance=training.statistics_provenance(catalog),
    )
    expected = ResidualStatistics(0.3, -0.2, 1.2)
    load_or_compute_residual_statistics(
        project_config.diffusion.residual_statistics_dir,
        identity,
        lambda: (expected, 100),
    )
    monkeypatch.setattr(
        training,
        "load_checkpoint_bundle",
        lambda *_args: (DeterministicUNet(base_channels=4, depth=2), statistics, {}),
    )

    def fail_dataset(*_args, **_kwargs):
        raise AssertionError("cache hit must not construct/load the train dataset")

    monkeypatch.setattr(training, "UVDownscalerDataset", fail_dataset)
    result = training.prepare_residual_statistics(project_config)
    assert result == (
        expected,
        residual_statistics_cache_path(tmp_path / "cache", identity),
        100,
        True,
    )


def test_prepare_computes_from_train_loader_and_force_recomputes(
    tmp_path: Path, project_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    from uvdownscaler.models.deterministic import DeterministicUNet

    checkpoint = tmp_path / "deterministic.ckpt"
    checkpoint.write_bytes(b"checkpoint")
    project_config.training.deterministic_checkpoint = str(checkpoint)
    project_config.diffusion.residual_statistics_dir = str(tmp_path / "cache")
    statistics = TrainingStatistics(
        input_wind=WindStatistics(1.0, 2.0, 3.0, 4.0),
        target_wind=WindStatistics(5.0, 2.0, 6.0, 3.0),
        terrain=TerrainStatistics(0.0, 1.0),
    )
    torch_model = DeterministicUNet(base_channels=4, depth=2)
    monkeypatch.setattr(
        training,
        "load_checkpoint_bundle",
        lambda *_args: (torch_model, statistics, {}),
    )

    torch.manual_seed(401)
    expected_rng_state = torch.random.get_rng_state()
    first = training.prepare_residual_statistics(project_config)
    assert torch.equal(torch.random.get_rng_state(), expected_rng_state)
    assert first[0].sigma_data > 0
    assert first[2] > 0
    assert first[3] is False
    assert first[1].is_file()

    def fail_dataset(*_args, **_kwargs):
        raise AssertionError("ordinary cache hit must not load train data")

    monkeypatch.setattr(training, "UVDownscalerDataset", fail_dataset)
    torch.random.set_rng_state(expected_rng_state)
    reused = training.prepare_residual_statistics(project_config)
    assert torch.equal(torch.random.get_rng_state(), expected_rng_state)
    assert reused[0] == first[0]
    assert reused[3] is True

    monkeypatch.undo()
    monkeypatch.setattr(
        training,
        "load_checkpoint_bundle",
        lambda *_args: (torch_model, statistics, {}),
    )
    forced = training.prepare_residual_statistics(project_config, force=True)
    assert forced[3] is False
    assert forced[0] == first[0]


def test_residual_statistics_cache_rejects_invalid_statistics(tmp_path: Path) -> None:
    with pytest.raises(DataValidationError, match="invalid"):
        load_or_compute_residual_statistics(
            tmp_path,
            {"model": "abc"},
            lambda: (ResidualStatistics(0.0, 0.0, float("nan")), 1),
        )


def test_resume_checkpoint_requires_matching_identity_and_exact_statistics() -> None:
    identity = {"model": "abc"}
    statistics = ResidualStatistics(0.2, -0.1, 1.5)
    checkpoint = {
        "residual_statistics_identity": identity,
        "residual_statistics": statistics.to_dict(),
    }
    residual_statistics_match(identity, statistics, checkpoint)

    with pytest.raises(DataValidationError, match="missing"):
        residual_statistics_match(identity, statistics, {})
    with pytest.raises(DataValidationError, match="identity"):
        residual_statistics_match({"model": "different"}, statistics, checkpoint)
    checkpoint["residual_statistics"] = {**statistics.to_dict(), "sigma_data": 1.6}
    with pytest.raises(DataValidationError, match="values differ"):
        residual_statistics_match(identity, statistics, checkpoint)


def test_diffusion_lightning_checkpoint_persists_identity_and_exact_values(
    project_config,
) -> None:
    from uvdownscaler.models.deterministic import DeterministicUNet
    from uvdownscaler.training import DiffusionLightningModule

    training_statistics = TrainingStatistics(
        input_wind=WindStatistics(1.0, 2.0, 3.0, 4.0),
        target_wind=WindStatistics(5.0, 2.0, 6.0, 3.0),
        terrain=TerrainStatistics(0.0, 1.0),
    )
    residual_statistics = ResidualStatistics(0.2, -0.1, 1.5)
    identity = {"deterministic_checkpoint_sha256": "abc"}
    module = DiffusionLightningModule(
        project_config,
        training_statistics,
        DeterministicUNet(base_channels=4, depth=2),
        residual_statistics,
        identity,
    )
    checkpoint: dict[str, object] = {}
    module.on_save_checkpoint(checkpoint)
    assert checkpoint["residual_statistics_identity"] == identity
    assert checkpoint["residual_statistics"] == residual_statistics.to_dict()
    assert checkpoint["diffusion_head_mode"] == "shared"
    module.on_load_checkpoint(checkpoint)

    project_config.diffusion.head_mode = "land_sea"
    land_sea_module = DiffusionLightningModule(
        project_config,
        training_statistics,
        DeterministicUNet(base_channels=4, depth=2),
        residual_statistics,
        identity,
    )
    land_sea_checkpoint: dict[str, object] = {}
    land_sea_module.on_save_checkpoint(land_sea_checkpoint)
    assert land_sea_checkpoint["diffusion_head_mode"] == "land_sea"
    land_sea_module.on_load_checkpoint(land_sea_checkpoint)
    with pytest.raises(ConfigurationError, match="does not match configured mode"):
        land_sea_module.on_load_checkpoint(checkpoint)
    legacy_checkpoint = dict(checkpoint)
    legacy_checkpoint.pop("diffusion_head_mode")
    with pytest.raises(ConfigurationError, match="does not match configured mode"):
        land_sea_module.on_load_checkpoint(legacy_checkpoint)
    checkpoint["diffusion_head_mode"] = []
    with pytest.raises(ConfigurationError, match="invalid diffusion_head_mode"):
        land_sea_module.on_load_checkpoint(checkpoint)

    with pytest.raises(DataValidationError, match="missing"):
        module.on_load_checkpoint({})
