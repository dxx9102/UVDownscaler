"""CF-style NetCDF prediction writer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import xarray as xr
from torch.utils.data import DataLoader

from uvdownscaler.config import ProjectConfig
from uvdownscaler.data import NetCDFCatalog, UVDownscalerDataset, close_worker_files
from uvdownscaler.inference import (
    Stage,
    WindInference,
    diffusion_batch_seed,
    inference_loader_batch_size,
    resolve_device,
)


def predict_split(
    config: ProjectConfig,
    *,
    stage: Stage,
    checkpoint: str,
    split: str,
    output: str | Path,
    device_request: str = "auto",
    save_members: bool = False,
    limit: int | None = None,
    start: str | None = None,
    end: str | None = None,
    members_override: int | None = None,
    seed_override: int | None = None,
) -> Path:
    """Run inference and write source-coordinate-preserving ensemble statistics."""

    device = resolve_device(device_request)
    diffusion_values: dict[str, float | int] = {
        "sampler_steps": config.diffusion.sampler_steps,
        "ensemble_members": config.diffusion.ensemble_members,
        "member_chunk_size": config.diffusion.member_chunk_size,
        "seed": config.diffusion.seed,
        "sigma_min": config.diffusion.sigma_min,
        "sigma_max": config.diffusion.sigma_max,
        "rho": config.diffusion.rho,
    }
    inference = WindInference(stage, checkpoint, device, diffusion_values, config)
    config.data.static_feature_set = inference.feature_set
    if members_override is not None:
        inference.members = members_override
    if seed_override is not None:
        inference.seed = seed_override
    catalog = NetCDFCatalog(config)
    expected_grid = inference.payload["grid"]
    if list(catalog.shape) != expected_grid["shape"]:
        raise ValueError(
            f"Checkpoint grid {expected_grid['shape']} does not match data grid {catalog.shape}."
        )
    if not np.allclose(catalog.high_lat, expected_grid["latitude"].numpy(), equal_nan=False):
        raise ValueError("Checkpoint latitude coordinates do not match source target coordinates.")
    if not np.allclose(catalog.high_lon, expected_grid["longitude"].numpy(), equal_nan=False):
        raise ValueError("Checkpoint longitude coordinates do not match source target coordinates.")
    dataset = UVDownscalerDataset(catalog, split, inference.statistics)
    selected_times = dataset.times
    if start is not None:
        selected_times = [item for item in selected_times if item >= np.datetime64(start)]
    if end is not None:
        selected_times = [item for item in selected_times if item <= np.datetime64(end)]
    if limit is not None:
        selected_times = selected_times[:limit]
    if not selected_times:
        raise ValueError("No target times remain after split/start/end/limit filtering.")
    dataset.times = selected_times
    loader = DataLoader(
        dataset,
        batch_size=inference_loader_batch_size(config, stage),
        shuffle=False,
        num_workers=0,
    )

    fields: dict[str, list[np.ndarray]] = {
        name: [] for name in ("u10", "v10", "u10_std", "v10_std", "spread")
    }
    member_fields: dict[str, list[np.ndarray]] = (
        {"u10_member": [], "v10_member": []} if save_members else {}
    )
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            moved = {key: value.to(device) for key, value in batch.items()}
            if stage == "deterministic":
                mean = inference.deterministic_batch(moved)
                standard_deviation = mean.new_zeros(mean.shape)
                ensemble = None
            else:
                ensemble, mean = inference.diffusion_ensemble(
                    moved, seed=diffusion_batch_seed(inference.seed, batch_index)
                )
                standard_deviation = ensemble.std(dim=0, unbiased=False)
            spread = torch.sqrt(standard_deviation.square().sum(dim=1))
            cpu_mean = mean.cpu().numpy()
            cpu_std = standard_deviation.cpu().numpy()
            fields["u10"].append(cpu_mean[:, 0])
            fields["v10"].append(cpu_mean[:, 1])
            fields["u10_std"].append(cpu_std[:, 0])
            fields["v10_std"].append(cpu_std[:, 1])
            fields["spread"].append(spread.cpu().numpy())
            if ensemble is not None and save_members:
                cpu_members = ensemble.cpu().numpy()
                member_fields["u10_member"].append(cpu_members[:, :, 0])
                member_fields["v10_member"].append(cpu_members[:, :, 1])

    concatenated = {name: np.concatenate(values, axis=0) for name, values in fields.items()}
    speed_values = np.sqrt(concatenated["u10"] ** 2 + concatenated["v10"] ** 2)
    data_vars: dict[str, Any] = {
        "u10": (
            ("time", "lat", "lon"),
            concatenated["u10"],
            {"long_name": "10 m zonal wind", "units": "m s-1"},
        ),
        "v10": (
            ("time", "lat", "lon"),
            concatenated["v10"],
            {"long_name": "10 m meridional wind", "units": "m s-1"},
        ),
        "wind_speed": (
            ("time", "lat", "lon"),
            speed_values,
            {"long_name": "10 m wind speed", "units": "m s-1"},
        ),
        "u10_std": (
            ("time", "lat", "lon"),
            concatenated["u10_std"],
            {"long_name": "ensemble standard deviation of u10", "units": "m s-1"},
        ),
        "v10_std": (
            ("time", "lat", "lon"),
            concatenated["v10_std"],
            {"long_name": "ensemble standard deviation of v10", "units": "m s-1"},
        ),
        "spread": (
            ("time", "lat", "lon"),
            concatenated["spread"],
            {"long_name": "vector wind ensemble spread", "units": "m s-1"},
        ),
    }
    if save_members:
        for name, values in member_fields.items():
            array = np.concatenate(values, axis=1)
            data_vars[name] = (
                ("member", "time", "lat", "lon"),
                array,
                {"long_name": name.replace("_member", " ensemble member"), "units": "m s-1"},
            )
    output_dataset = xr.Dataset(
        data_vars=data_vars,
        coords={
            "time": np.asarray(selected_times, dtype="datetime64[ns]"),
            "lat": (
                "lat",
                catalog.high_lat,
                {"standard_name": "latitude", "units": "degrees_north"},
            ),
            "lon": (
                "lon",
                catalog.high_lon,
                {"standard_name": "longitude", "units": "degrees_east"},
            ),
            "member": ("member", np.arange(inference.members, dtype=np.int32)),
        },
        attrs={
            "Conventions": "CF-1.10",
            "title": f"UVDownscaler {stage} prediction for {split} split",
            "source": "ERA5 low-resolution wind and ICON high-resolution target domain",
            "history": "Generated by uvdownscaler",
            "ensemble_members": inference.members if stage == "diffusion" else 1,
            "sampler_steps": inference.diffusion_steps if stage == "diffusion" else 0,
        },
    )
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    output_dataset.to_netcdf(destination, engine="netcdf4")
    output_dataset.close()
    close_worker_files(dataset)
    return destination
