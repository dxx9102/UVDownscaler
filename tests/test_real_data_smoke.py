from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch
import xarray as xr
from torch.utils.data import DataLoader

from uvdownscaler.checkpoint import save_checkpoint_bundle
from uvdownscaler.config import load_config
from uvdownscaler.data import (
    NetCDFCatalog,
    ResidualStatistics,
    TerrainStatistics,
    TrainingStatistics,
    UVDownscalerDataset,
    WindStatistics,
)
from uvdownscaler.models.deterministic import DeterministicUNet, deterministic_loss
from uvdownscaler.prediction import predict_split
from uvdownscaler.training import DiffusionLightningModule

pytestmark = pytest.mark.skipif(
    os.environ.get("UVDOWNSCALER_RUN_REAL_SMOKE") != "1",
    reason="set UVDOWNSCALER_RUN_REAL_SMOKE=1 to run real NetCDF/GPU smoke",
)


def test_real_netcdf_and_gpu_stages(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.fail("Real smoke requires CUDA; no CPU fallback is permitted.")
    config = load_config(Path("configs/default.yaml"))
    config.data.num_workers = 2
    config.data.persistent_workers = False
    config.diffusion.sampler_steps = 2
    config.diffusion.ensemble_members = 16
    statistics = TrainingStatistics(
        input_wind=WindStatistics(0.0, 5.0, 0.0, 5.0),
        target_wind=WindStatistics(0.0, 5.0, 0.0, 5.0),
        terrain=TerrainStatistics(0.0, 1.0),
    )
    catalog = NetCDFCatalog(config)
    dataset = UVDownscalerDataset(catalog, "val", statistics)
    batch = next(
        iter(
            DataLoader(
                dataset,
                batch_size=config.diffusion.train_batch_size,
                num_workers=2,
                shuffle=False,
            )
        )
    )
    assert batch["wind"].shape == (config.diffusion.train_batch_size, 3, 2, 281, 321)
    assert batch["time_features"].shape == (config.diffusion.train_batch_size, 4)
    assert torch.isfinite(batch["wind"]).all()

    device = torch.device("cuda:0")
    moved = {key: value.to(device) for key, value in batch.items()}
    deterministic = DeterministicUNet(
        base_channels=config.model.base_channels,
        depth=config.model.depth,
    ).to(device)
    deterministic.train()
    torch.cuda.reset_peak_memory_stats(device)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        model_input = torch.cat((moved["wind"].flatten(1, 2), moved["terrain"], moved["mask"]), 1)
        residual = deterministic(model_input, moved["time_features"])
        loss, _, _ = deterministic_loss(
            residual,
            moved["target"] - moved["baseline"],
            moved["mask"],
            gradient_weight=0.1,
        )
    assert torch.isfinite(loss)
    loss.backward()
    assert any(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in deterministic.parameters()
    )
    deterministic_peak = torch.cuda.max_memory_reserved(device)
    print(f"deterministic_train_peak_gib={deterministic_peak / 2**30:.2f}")
    assert deterministic_peak < torch.cuda.get_device_properties(device).total_memory
    deterministic.zero_grad(set_to_none=True)
    del loss, model_input, moved, residual
    torch.cuda.empty_cache()
    moved = {key: value.to(device) for key, value in batch.items()}
    checkpoint = save_checkpoint_bundle(
        tmp_path / "deterministic.ckpt",
        stage="deterministic",
        model=deterministic,
        config=config,
        statistics=statistics,
        latitude=catalog.high_lat,
        longitude=catalog.high_lon,
    )

    diffusion = DiffusionLightningModule(
        config,
        statistics,
        deterministic,
        ResidualStatistics(0.0, 0.0, 1.0),
    ).to(device)
    diffusion.train()
    torch.cuda.reset_peak_memory_stats(device)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        diffusion_loss = diffusion.training_step(moved, 0)
    assert torch.isfinite(diffusion_loss)
    diffusion_loss.backward()
    assert any(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in diffusion.denoiser.parameters()
    )
    diffusion_peak = torch.cuda.max_memory_reserved(device)
    print(f"diffusion_train_peak_gib={diffusion_peak / 2**30:.2f}")
    assert diffusion_peak < torch.cuda.get_device_properties(device).total_memory
    diffusion_checkpoint = save_checkpoint_bundle(
        tmp_path / "diffusion.ckpt",
        stage="diffusion",
        model=diffusion.denoiser,
        config=config,
        statistics=statistics,
        latitude=catalog.high_lat,
        longitude=catalog.high_lon,
        residual_statistics=ResidualStatistics(0.0, 0.0, 1.0),
        deterministic_model=deterministic,
    )
    del diffusion, diffusion_loss, deterministic, moved
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    output = predict_split(
        config,
        stage="diffusion",
        checkpoint=str(diffusion_checkpoint),
        split="test",
        output=tmp_path / "real_ensemble.nc",
        device_request="cuda",
        save_members=True,
        limit=1,
    )
    inference_peak = torch.cuda.max_memory_reserved(device)
    print(f"diffusion_inference_peak_gib={inference_peak / 2**30:.2f}")
    assert inference_peak < torch.cuda.get_device_properties(device).total_memory
    with xr.open_dataset(output) as result:
        assert result.sizes["member"] == 16
        assert result.sizes["lat"] == 281 and result.sizes["lon"] == 321
        assert torch.isfinite(torch.from_numpy(result.u10.values)).all()
        assert torch.isfinite(torch.from_numpy(result.spread.values)).all()
        np.testing.assert_allclose(
            result.u10.values,
            result.u10_member.mean("member").values,
            rtol=1e-5,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            result.v10.values,
            result.v10_member.mean("member").values,
            rtol=1e-5,
            atol=1e-5,
        )
    assert checkpoint.is_file()
