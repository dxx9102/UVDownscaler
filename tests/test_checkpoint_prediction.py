from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import xarray as xr
from torch.utils.data import DataLoader

from uvdownscaler.checkpoint import (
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
from uvdownscaler.evaluation import evaluate_split
from uvdownscaler.inference import (
    WindInference,
    diffusion_batch_seed,
    inference_loader_batch_size,
)
from uvdownscaler.models.deterministic import DeterministicUNet
from uvdownscaler.models.diffusion import EDMPrecond
from uvdownscaler.prediction import predict_split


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
    assert payload["config"]["data"]["root"] == "${UVDOWNSCALER_DATA_ROOT}"
    for left, right in zip(model.state_dict().values(), loaded.state_dict().values(), strict=True):
        assert torch.equal(left, right)
    with pytest.raises(CheckpointCompatibilityError, match="stage"):
        load_checkpoint_bundle(path, "diffusion")
    payload = load_checkpoint_payload(path)
    payload["schema_version"] = 999
    corrupt = tmp_path / "corrupt.ckpt"
    torch.save(payload, corrupt)
    with pytest.raises(CheckpointCompatibilityError, match="schema"):
        load_checkpoint_payload(corrupt)


def test_deterministic_prediction_netcdf_fields(
    project_config: ProjectConfig, tmp_path: Path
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
        assert {"u10", "v10", "wind_speed", "u10_std", "v10_std", "spread"} <= set(
            dataset.data_vars
        )
        assert dataset.sizes["lat"] == 9 and dataset.sizes["lon"] == 15
        assert dataset.lat.values[0] > dataset.lat.values[-1]
        assert np.all(dataset.u10_std.values == 0.0)
        assert dataset.attrs["Conventions"] == "CF-1.10"


def test_diffusion_batch_seed_sequence_is_stable() -> None:
    first = [diffusion_batch_seed(1234, index) for index in range(4)]
    second = [diffusion_batch_seed(1234, index) for index in range(4)]
    assert first == second == [1234, 1235, 1236, 1237]

    def initial_noise(seed: int) -> torch.Tensor:
        generator = torch.Generator().manual_seed(seed)
        return torch.randn(2, 3, 4, generator=generator)

    assert not torch.equal(initial_noise(first[0]), initial_noise(first[1]))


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
    dataset = UVDownscalerDataset(catalog, "val", stats)
    batch = next(
        iter(
            DataLoader(
                dataset,
                batch_size=inference_loader_batch_size(project_config, "diffusion"),
                shuffle=False,
            )
        )
    )
    direct_members, direct_mean = inference.diffusion_ensemble(batch)
    deterministic_prediction = inference.deterministic_batch(batch)
    assert torch.equal(direct_mean, direct_members.mean(dim=0))
    assert not torch.allclose(direct_mean, deterministic_prediction)
    close_worker_files(dataset)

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
    expected_spread = np.sqrt(member_wind.var(axis=0, ddof=0).mean(axis=1)).mean(axis=(-2, -1))[0]
    expected_skill = np.linalg.norm(prediction_mean - target, axis=0).mean()
    metrics = evaluate_split(
        project_config,
        stage="diffusion",
        checkpoint=str(checkpoint),
        split="val",
        device_request="cpu",
        limit=1,
    )["metrics"]["all"]
    assert seed_calls == [7, 8, 7]
    assert metrics["spread"] == pytest.approx(expected_spread, rel=1e-6, abs=1e-6)
    assert metrics["spread_skill"] == pytest.approx(
        expected_spread / expected_skill,
        rel=1e-6,
        abs=1e-6,
    )
