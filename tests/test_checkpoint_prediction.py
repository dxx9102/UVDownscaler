from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
import xarray as xr
from torch.utils.data import DataLoader

from uvdownscaler.checkpoint import (
    BUNDLE_SCHEMA_VERSION,
    load_checkpoint_bundle,
    load_checkpoint_payload,
    save_checkpoint_bundle,
)
from uvdownscaler.config import ProjectConfig
from uvdownscaler.data import (
    NetCDFCatalog,
    ResidualStatistics,
    UVDownscalerDataset,
    close_worker_files,
    compute_training_statistics,
)
from uvdownscaler.errors import CheckpointCompatibilityError
from uvdownscaler.evaluation import evaluate_split, write_metrics
from uvdownscaler.inference import (
    WindInference,
    diffusion_batch_seed,
    inference_loader_batch_size,
)
from uvdownscaler.models.deterministic import DeterministicUNet
from uvdownscaler.models.diffusion import EDMPrecond
from uvdownscaler.prediction import predict_split
from uvdownscaler.training import deterministic_physical_prediction


def test_checkpoint_roundtrip_and_stage_mismatch(
    project_config: ProjectConfig, tmp_path: Path
) -> None:
    catalog = NetCDFCatalog(project_config)
    stats = compute_training_statistics(catalog)
    model = DeterministicUNet(base_channels=4, depth=2)
    path = save_checkpoint_bundle(
        tmp_path / "roundtrip.ckpt",
        stage="deterministic",
        model=model,
        config=project_config,
        statistics=stats,
        latitude=catalog.high_lat,
        longitude=catalog.high_lon,
    )
    loaded, loaded_stats, payload = load_checkpoint_bundle(path, "deterministic")
    assert isinstance(loaded, DeterministicUNet)
    assert loaded_stats.to_dict() == stats.to_dict()
    assert payload["schema_version"] == BUNDLE_SCHEMA_VERSION == 3
    assert payload["config"]["data"]["root"] == "${UVDOWNSCALER_DATA_ROOT}"
    assert payload["model_config"]["time_embedding_dim"] == project_config.model.time_embedding_dim
    assert payload["data_contract"]["time_feature_version"] == "periodic-sin-cos-v1"
    assert payload["data_contract"]["time_feature_order"] == [
        "sin_time_of_day",
        "cos_time_of_day",
        "sin_day_position",
        "cos_day_position",
    ]
    assert payload["data_contract"]["normalization_version"] == "input-lowres-v1-land-terrain-v1"
    assert payload["data_contract"]["terrain_normalization"] == "land_only_signed_log1p_sea_zero"
    assert payload["data_contract"]["model_channels"][-2:] == [
        "terrain_land_signed_log1p_normalized_sea_zero",
        "land_sea_mask",
    ]
    for left, right in zip(model.state_dict().values(), loaded.state_dict().values(), strict=True):
        assert torch.equal(left, right)
    with pytest.raises(CheckpointCompatibilityError, match="stage"):
        load_checkpoint_bundle(path, "diffusion")
    payload = load_checkpoint_payload(path)
    payload["schema_version"] = 1
    old_schema = tmp_path / "old-schema.ckpt"
    torch.save(payload, old_schema)
    with pytest.raises(CheckpointCompatibilityError, match="predates required time FiLM"):
        load_checkpoint_payload(old_schema)

    payload = load_checkpoint_payload(path)
    payload["schema_version"] = 2
    old_normalization = tmp_path / "old-normalization.ckpt"
    torch.save(payload, old_normalization)
    with pytest.raises(CheckpointCompatibilityError, match="old normalization"):
        load_checkpoint_payload(old_normalization)

    payload = load_checkpoint_payload(path)
    payload["data_contract"]["time_feature_order"].reverse()
    contract_mismatch = tmp_path / "contract-mismatch.ckpt"
    torch.save(payload, contract_mismatch)
    with pytest.raises(CheckpointCompatibilityError, match="time-feature order"):
        load_checkpoint_payload(contract_mismatch)

    payload = load_checkpoint_payload(path)
    del payload["model_config"]["time_embedding_dim"]
    missing_time_dim = tmp_path / "missing-time-dim.ckpt"
    torch.save(payload, missing_time_dim)
    with pytest.raises(CheckpointCompatibilityError, match="time_embedding_dim"):
        load_checkpoint_bundle(missing_time_dim, "deterministic")

    payload = load_checkpoint_payload(path)
    payload["schema_version"] = 999
    corrupt = tmp_path / "corrupt.ckpt"
    torch.save(payload, corrupt)
    with pytest.raises(CheckpointCompatibilityError, match="schema"):
        load_checkpoint_payload(corrupt)


def test_sea_scale_residual_deterministic_checkpoint_roundtrip_prediction(
    project_config: ProjectConfig, tmp_path: Path
) -> None:
    project_config.model.deterministic_head_mode = "sea_scale_residual"
    catalog = NetCDFCatalog(project_config)
    stats = compute_training_statistics(catalog)
    model = DeterministicUNet(
        base_channels=4, depth=2, deterministic_head_mode="sea_scale_residual"
    )
    path = save_checkpoint_bundle(
        tmp_path / "sea-scale-deterministic.ckpt",
        stage="deterministic",
        model=model,
        config=project_config,
        statistics=stats,
        latitude=catalog.high_lat,
        longitude=catalog.high_lon,
    )
    loaded, _, payload = load_checkpoint_bundle(path, "deterministic")
    assert payload["model_config"]["deterministic_head_mode"] == "sea_scale_residual"
    assert isinstance(loaded, DeterministicUNet)
    inputs = torch.randn(1, 8, 9, 15)
    times = torch.randn(1, 4)
    with torch.no_grad():
        torch.testing.assert_close(model(inputs, times), loaded(inputs, times))


def test_nondefault_time_embedding_dimension_checkpoint_roundtrip(
    project_config: ProjectConfig, tmp_path: Path
) -> None:
    project_config.model.time_embedding_dim = 5
    catalog = NetCDFCatalog(project_config)
    stats = compute_training_statistics(catalog)
    model = DeterministicUNet(base_channels=4, depth=2, time_embedding_dim=5)
    checkpoint = save_checkpoint_bundle(
        tmp_path / "time-dimension.ckpt",
        stage="deterministic",
        model=model,
        config=project_config,
        statistics=stats,
        latitude=catalog.high_lat,
        longitude=catalog.high_lon,
    )

    loaded, _, payload = load_checkpoint_bundle(checkpoint, "deterministic")
    assert isinstance(loaded, DeterministicUNet)
    assert payload["model_config"]["time_embedding_dim"] == 5
    assert isinstance(loaded.backbone.time_mlp[0], torch.nn.Linear)
    assert loaded.backbone.time_mlp[0].out_features == 5
    assert isinstance(loaded.backbone.time_mlp[2], torch.nn.Linear)
    assert loaded.backbone.time_mlp[2].in_features == 5
    for left, right in zip(model.state_dict().values(), loaded.state_dict().values(), strict=True):
        assert torch.equal(left, right)


def test_deterministic_prediction_netcdf_fields(
    project_config: ProjectConfig, tmp_path: Path, monkeypatch
) -> None:
    catalog = NetCDFCatalog(project_config)
    stats = compute_training_statistics(catalog)
    model = DeterministicUNet(base_channels=4, depth=2)
    checkpoint = save_checkpoint_bundle(
        tmp_path / "deterministic.ckpt",
        stage="deterministic",
        model=model,
        config=project_config,
        statistics=stats,
        latitude=catalog.high_lat,
        longitude=catalog.high_lon,
    )
    monkeypatch.setattr(
        "uvdownscaler.data.load_statistics",
        lambda *args, **kwargs: pytest.fail("prediction attempted to load local statistics"),
    )
    monkeypatch.setattr(
        NetCDFCatalog,
        "ensure_high_res_cached",
        lambda *args, **kwargs: pytest.fail("prediction unexpectedly preloaded test targets"),
    )
    output = predict_split(
        project_config,
        stage="deterministic",
        checkpoint=str(checkpoint),
        split="test",
        output=tmp_path / "prediction.nc",
        device_request="cpu",
        limit=1,
    )
    with xr.open_dataset(output) as dataset:
        assert set(dataset.data_vars) == {
            "u10",
            "v10",
            "wind_speed",
            "u10_std",
            "v10_std",
            "spread",
        }
        assert dataset.u10.dims == ("time", "lat", "lon")
        np.testing.assert_array_equal(
            dataset.time.values,
            np.asarray([catalog.times_for_split("test")[0]], dtype="datetime64[ns]"),
        )
        assert dataset.sizes["lat"] == 9 and dataset.sizes["lon"] == 15
        assert dataset.lat.values[0] > dataset.lat.values[-1]
        assert np.all(dataset.u10_std.values == 0.0)
        assert dataset.attrs["Conventions"] == "CF-1.10"


def test_test_evaluation_preloads_after_limit_and_logs_summary(
    project_config: ProjectConfig, tmp_path: Path, monkeypatch, caplog
) -> None:
    catalog = NetCDFCatalog(project_config)
    stats = compute_training_statistics(catalog)
    checkpoint = save_checkpoint_bundle(
        tmp_path / "deterministic.ckpt",
        stage="deterministic",
        model=DeterministicUNet(base_channels=4, depth=2),
        config=project_config,
        statistics=stats,
        latitude=catalog.high_lat,
        longitude=catalog.high_lon,
    )
    calls: list[list[np.datetime64]] = []
    original_ensure = NetCDFCatalog.ensure_high_res_cached
    original_times_for_split = NetCDFCatalog.times_for_split

    def record_ensure(self, times):
        selected = list(times)
        calls.append(selected)
        return original_ensure(self, selected)

    monkeypatch.setattr(NetCDFCatalog, "ensure_high_res_cached", record_ensure)
    monkeypatch.setattr(
        NetCDFCatalog,
        "times_for_split",
        lambda self, split: (
            [*original_times_for_split(self, split), np.datetime64("2024-10-31T00:00", "h")]
            if split == "test"
            else original_times_for_split(self, split)
        ),
    )
    caplog.set_level("WARNING", logger="uvdownscaler.data")
    # Evaluation loads and records the same canonical target, including symlinks.
    checkpoint_link = tmp_path / "checkpoint-link.ckpt"
    checkpoint_link.symlink_to(checkpoint)
    monkeypatch.chdir(tmp_path)
    result = evaluate_split(
        project_config,
        stage="deterministic",
        checkpoint="checkpoint-link.ckpt",
        split="test",
        device_request="cpu",
        limit=1,
    )
    assert result["checkpoint"] == str(checkpoint.resolve())
    metrics_path = tmp_path / "metrics" / "deterministic_test.json"
    write_metrics(result, metrics_path)
    assert (
        json.loads(metrics_path.read_text(encoding="utf-8"))["checkpoint"] == "deterministic.ckpt"
    )
    assert result["samples"] == 1
    assert set(result["baseline_metrics"]) == {"all", "land", "sea"}
    month_key = str(np.datetime64(catalog.times_for_split("test")[0], "M"))
    assert list(result["monthly"]) == [month_key]
    assert result["monthly"][month_key]["samples"] == 1
    assert set(result["monthly"][month_key]["baseline_metrics"]) == {
        "all",
        "land",
        "sea",
    }
    first_sample = UVDownscalerDataset(catalog, "test", stats)[0]
    baseline_error = first_sample["raw_baseline"].numpy() - first_sample["raw_target"].numpy()
    expected_baseline_vector_rmse = np.sqrt(np.mean(np.sum(baseline_error**2, axis=0)))
    assert result["baseline_metrics"]["all"]["vector_rmse"] == pytest.approx(
        expected_baseline_vector_rmse
    )
    assert len(calls) == 1
    assert calls[0] == catalog.times_for_split("test")[:1]
    assert "High-resolution target cache ready" in caplog.text

    project_config.data.cache_high_res = False
    calls.clear()
    disabled_result = evaluate_split(
        project_config,
        stage="deterministic",
        checkpoint=str(checkpoint),
        split="test",
        device_request="cpu",
        limit=1,
    )
    assert calls == []
    assert disabled_result["metrics"] == result["metrics"]


def test_checkpoint_bundle_stores_relative_training_artifact_paths(
    project_config: ProjectConfig, tmp_path: Path, monkeypatch
) -> None:
    catalog = NetCDFCatalog(project_config)
    statistics = compute_training_statistics(catalog)
    source_root = tmp_path / "source"
    artifact_dir = source_root / "artifacts"
    artifact_dir.mkdir(parents=True)
    deterministic_checkpoint = artifact_dir / "deterministic.ckpt"
    deterministic_checkpoint.touch()
    absolute_paths = {
        "log_dir": source_root / "logs",
        "checkpoint_dir": artifact_dir,
        "deterministic_checkpoint": deterministic_checkpoint,
        "diffusion_checkpoint": artifact_dir / "diffusion.ckpt",
        "resume": source_root / "resume.ckpt",
    }
    for field, value in absolute_paths.items():
        setattr(project_config.training, field, str(value))
    monkeypatch.chdir(source_root)

    path = save_checkpoint_bundle(
        absolute_paths["diffusion_checkpoint"],
        stage="diffusion",
        model=EDMPrecond(sigma_data=1.0, base_channels=4, depth=2),
        config=project_config,
        statistics=statistics,
        latitude=catalog.high_lat,
        longitude=catalog.high_lon,
        residual_statistics=ResidualStatistics(0.0, 0.0, 1.0),
        deterministic_model=DeterministicUNet(base_channels=4, depth=2),
    )
    payload = load_checkpoint_payload(path)
    training = payload["config"]["training"]

    assert training == {
        **project_config.to_dict()["training"],
        "log_dir": "logs",
        "checkpoint_dir": "artifacts",
        "deterministic_checkpoint": "artifacts/deterministic.ckpt",
        "diffusion_checkpoint": "artifacts/diffusion.ckpt",
        "resume": "resume.ckpt",
    }
    relocated_root = tmp_path / "relocated"
    shutil.copytree(source_root, relocated_root)
    monkeypatch.chdir(relocated_root)

    import uvdownscaler.visualization as visualization

    relocated_payload = load_checkpoint_payload("artifacts/diffusion.ckpt")
    settings, resolved_checkpoint = visualization._validate_comparison_inputs(
        case_report_metadata={"checkpoint": "artifacts/deterministic.ckpt"},
        checkpoint_payload=relocated_payload,
    )
    assert resolved_checkpoint == relocated_root / "artifacts" / "deterministic.ckpt"
    assert settings["ensemble_members"] == project_config.diffusion.ensemble_members


def test_diffusion_batch_seed_sequence_is_stable() -> None:
    first = [diffusion_batch_seed(1234, index) for index in range(4)]
    second = [diffusion_batch_seed(1234, index) for index in range(4)]
    assert first == second == [1234, 1235, 1236, 1237]

    def initial_noise(seed: int) -> torch.Tensor:
        generator = torch.Generator().manual_seed(seed)
        return torch.randn(2, 3, 4, generator=generator)

    assert not torch.equal(initial_noise(first[0]), initial_noise(first[1]))


def test_diffusion_bundle_head_mode_roundtrip_and_legacy_default(
    project_config: ProjectConfig, tmp_path: Path
) -> None:
    catalog = NetCDFCatalog(project_config)
    statistics = compute_training_statistics(catalog)
    deterministic = DeterministicUNet(base_channels=4, depth=1)
    residual_statistics = ResidualStatistics(0.0, 0.0, 1.0)
    diffusion_settings = {
        "sampler_steps": 2,
        "ensemble_members": 1,
        "member_chunk_size": 1,
        "seed": 1,
        "sigma_min": 0.01,
        "sigma_max": 1.0,
        "rho": 7.0,
    }

    for head_mode in ("shared", "land_sea"):
        model = EDMPrecond(
            sigma_data=1.0,
            base_channels=4,
            depth=1,
            head_mode=head_mode,
        )
        checkpoint = save_checkpoint_bundle(
            tmp_path / f"{head_mode}.ckpt",
            stage="diffusion",
            model=model,
            config=project_config,
            statistics=statistics,
            latitude=catalog.high_lat,
            longitude=catalog.high_lon,
            residual_statistics=residual_statistics,
            deterministic_model=deterministic,
        )
        loaded, _, payload = load_checkpoint_bundle(checkpoint, "diffusion")
        assert isinstance(loaded, EDMPrecond)
        assert loaded.head_mode == head_mode
        assert payload["schema_version"] == BUNDLE_SCHEMA_VERSION == 3
        assert payload["diffusion_head_mode"] == head_mode
        inference = WindInference(
            "diffusion", str(checkpoint), torch.device("cpu"), diffusion_settings, project_config
        )
        assert isinstance(inference.model, EDMPrecond)
        assert inference.model.head_mode == head_mode

    legacy_payload = load_checkpoint_payload(tmp_path / "shared.ckpt")
    del legacy_payload["diffusion_head_mode"]
    legacy_path = tmp_path / "legacy-shared.ckpt"
    torch.save(legacy_payload, legacy_path)
    legacy_model, _, _ = load_checkpoint_bundle(legacy_path, "diffusion")
    assert isinstance(legacy_model, EDMPrecond)
    assert legacy_model.head_mode == "shared"
    invalid_payload = dict(legacy_payload)
    invalid_payload["diffusion_head_mode"] = []
    invalid_path = tmp_path / "invalid-mode.ckpt"
    torch.save(invalid_payload, invalid_path)
    with pytest.raises(CheckpointCompatibilityError, match="invalid diffusion_head_mode"):
        load_checkpoint_bundle(invalid_path, "diffusion")


def test_diffusion_prediction_member_fields(
    project_config: ProjectConfig, tmp_path: Path, monkeypatch
) -> None:
    catalog = NetCDFCatalog(project_config)
    stats = compute_training_statistics(catalog)
    deterministic = DeterministicUNet(base_channels=4, depth=2)
    denoiser = EDMPrecond(sigma_data=1.0, base_channels=4, depth=2)
    checkpoint = save_checkpoint_bundle(
        tmp_path / "diffusion.ckpt",
        stage="diffusion",
        model=denoiser,
        config=project_config,
        statistics=stats,
        latitude=catalog.high_lat,
        longitude=catalog.high_lon,
        residual_statistics=ResidualStatistics(0.0, 0.0, 1.0),
        deterministic_model=deterministic,
    )
    loaded_diffusion, _, diffusion_payload = load_checkpoint_bundle(checkpoint, "diffusion")
    assert isinstance(loaded_diffusion, EDMPrecond)
    assert diffusion_payload["model_config"]["time_embedding_dim"] == 8
    project_config.diffusion.ensemble_members = 2
    project_config.diffusion.seed = 7
    assert inference_loader_batch_size(project_config, "deterministic") == 2
    assert inference_loader_batch_size(project_config, "diffusion") == 1
    inference = WindInference(
        "diffusion",
        str(checkpoint),
        torch.device("cpu"),
        {
            "sampler_steps": project_config.diffusion.sampler_steps,
            "ensemble_members": project_config.diffusion.ensemble_members,
            "member_chunk_size": project_config.diffusion.member_chunk_size,
            "seed": 7,
            "sigma_min": project_config.diffusion.sigma_min,
            "sigma_max": project_config.diffusion.sigma_max,
            "rho": project_config.diffusion.rho,
        },
        project_config,
    )

    uv_dataset = UVDownscalerDataset(catalog, "val", stats)
    batch = next(
        iter(
            DataLoader(
                uv_dataset,
                batch_size=inference_loader_batch_size(project_config, "diffusion"),
                shuffle=False,
            )
        )
    )
    direct_members, direct_mean = inference.diffusion_ensemble(batch)
    deterministic_prediction = inference.deterministic_batch(batch)
    assert torch.equal(direct_mean, direct_members.mean(dim=0))
    assert not torch.allclose(direct_mean, deterministic_prediction)
    close_worker_files(uv_dataset)

    seed_calls: list[int | None] = []
    original_diffusion_ensemble = WindInference.diffusion_ensemble

    def record_diffusion_seed(
        inference_instance: WindInference,
        batch_input: dict[str, torch.Tensor],
        *,
        members: int | None = None,
        seed: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        seed_calls.append(seed)
        return original_diffusion_ensemble(
            inference_instance,
            batch_input,
            members=members,
            seed=seed,
        )

    monkeypatch.setattr(WindInference, "diffusion_ensemble", record_diffusion_seed)
    output = predict_split(
        project_config,
        stage="diffusion",
        checkpoint=str(checkpoint),
        split="val",
        output=tmp_path / "ensemble.nc",
        device_request="cpu",
        save_members=True,
        limit=2,
        members_override=2,
        seed_override=7,
    )
    assert seed_calls == [7, 8]
    with xr.open_dataset(output) as dataset:
        assert dataset.u10_member.dims == ("member", "time", "lat", "lon")
        assert dataset.sizes["member"] == 2
        assert dataset.sizes["time"] == 2
        assert np.isfinite(dataset.spread.values).all()
        np.testing.assert_allclose(
            dataset.u10.values,
            dataset.u10_member.mean("member").values,
            rtol=1e-6,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            dataset.v10.values,
            dataset.v10_member.mean("member").values,
            rtol=1e-6,
            atol=1e-6,
        )
        assert not np.allclose(
            dataset.u10.values[0],
            deterministic_prediction[0, 0].numpy(),
            rtol=1e-6,
            atol=1e-6,
        )
        prediction_mean = np.stack((dataset.u10.values[0], dataset.v10.values[0]), axis=0)
        member_wind = np.stack((dataset.u10_member.values, dataset.v10_member.values), axis=2)

    target = UVDownscalerDataset(catalog, "val", stats)[0]["raw_target"].numpy()
    expected_spread = np.sqrt(member_wind.var(axis=0, ddof=0).sum(axis=1)).mean(axis=(-2, -1))[0]
    expected_skill = np.linalg.norm(prediction_mean - target, axis=0).mean()
    evaluation_result = evaluate_split(
        project_config,
        stage="diffusion",
        checkpoint=str(checkpoint),
        split="val",
        device_request="cpu",
        limit=1,
    )
    assert evaluation_result["checkpoint"] == str(checkpoint.resolve())
    metrics = evaluation_result["metrics"]["all"]
    assert set(evaluation_result["baseline_metrics"]) == {"all", "land", "sea"}
    assert "fair_crps" not in evaluation_result["baseline_metrics"]["all"]
    month_key = str(np.datetime64(catalog.times_for_split("val")[0], "M"))
    assert list(evaluation_result["monthly"]) == [month_key]
    assert "fair_crps" in evaluation_result["monthly"][month_key]["metrics"]["all"]
    assert seed_calls == [7, 8, 7]
    assert metrics["spread"] == pytest.approx(expected_spread, rel=1e-6, abs=1e-6)
    assert metrics["spread_skill"] == pytest.approx(
        expected_spread / expected_skill,
        rel=1e-6,
        abs=1e-6,
    )


@pytest.mark.parametrize("head_mode", ["scale_residual", "sea_scale_residual"])
def test_diffusion_bundle_keeps_independent_embedded_deterministic_config(
    project_config: ProjectConfig, tmp_path: Path, head_mode: str
) -> None:
    catalog = NetCDFCatalog(project_config)
    stats = compute_training_statistics(catalog)
    project_config.model.base_channels = 8
    project_config.model.depth = 3
    embedded = DeterministicUNet(base_channels=4, depth=2, deterministic_head_mode=head_mode)
    denoiser = EDMPrecond(sigma_data=1.0, base_channels=8, depth=3)
    path = save_checkpoint_bundle(
        tmp_path / "independent-diffusion.ckpt",
        stage="diffusion",
        model=denoiser,
        config=project_config,
        statistics=stats,
        latitude=catalog.high_lat,
        longitude=catalog.high_lon,
        residual_statistics=ResidualStatistics(0.0, 0.0, 1.0),
        deterministic_model=embedded,
    )
    payload = load_checkpoint_payload(path)
    assert payload["model_config"]["base_channels"] == 8
    assert payload["deterministic_model_config"]["base_channels"] == 4
    assert payload["deterministic_model_config"]["depth"] == 2
    assert payload["deterministic_model_config"]["deterministic_head_mode"] == head_mode
    loaded, _, _ = load_checkpoint_bundle(path, "diffusion")
    assert isinstance(loaded, EDMPrecond)
    inference = WindInference(
        "diffusion",
        str(path),
        torch.device("cpu"),
        {
            "sampler_steps": 2,
            "ensemble_members": 2,
            "member_chunk_size": 1,
            "seed": 1,
            "sigma_min": 0.01,
            "sigma_max": 1.0,
            "rho": 3.0,
        },
        project_config,
    )
    assert inference.deterministic is not None
    assert inference.deterministic.deterministic_head_mode == head_mode
    batch = {
        "wind": torch.zeros(1, 3, 2, 5, 7),
        "terrain": torch.zeros(1, 1, 5, 7),
        "mask": torch.ones(1, 1, 5, 7),
        "time_features": torch.zeros(1, 4),
        "baseline": torch.ones(1, 2, 5, 7),
    }
    physical, total_correction = inference.deterministic_prediction(batch)
    assert physical.shape == (1, 2, 5, 7)
    assert total_correction.shape == (1, 2, 5, 7)
    expected_physical, expected_correction = deterministic_physical_prediction(
        embedded.eval(), batch, stats
    )
    torch.testing.assert_close(physical, expected_physical)
    torch.testing.assert_close(total_correction, expected_correction)


def test_old_deterministic_bundle_without_head_mode_loads_as_residual(
    project_config: ProjectConfig, tmp_path: Path
) -> None:
    catalog = NetCDFCatalog(project_config)
    stats = compute_training_statistics(catalog)
    model = DeterministicUNet(base_channels=4, depth=2)
    path = save_checkpoint_bundle(
        tmp_path / "old.ckpt",
        stage="deterministic",
        model=model,
        config=project_config,
        statistics=stats,
        latitude=catalog.high_lat,
        longitude=catalog.high_lon,
    )
    payload = load_checkpoint_payload(path)
    payload["model_config"].pop("deterministic_head_mode")
    torch.save(payload, path)
    loaded, _, _ = load_checkpoint_bundle(path, "deterministic")
    assert isinstance(loaded, DeterministicUNet)
    assert loaded.deterministic_head_mode == "residual"
