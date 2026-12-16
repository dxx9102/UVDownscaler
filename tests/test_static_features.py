"""Focused contracts for the versioned static-feature inputs."""

from pathlib import Path

import numpy as np
import pytest
import torch
import xarray as xr

from uvdownscaler.checkpoint import (
    load_checkpoint_bundle,
    load_checkpoint_payload,
    save_checkpoint_bundle,
)
from uvdownscaler.data import (
    CoastDistanceStatistics,
    NetCDFCatalog,
    ResidualStatistics,
    UVDownscalerDataset,
    compute_training_statistics,
)
from uvdownscaler.errors import (
    CheckpointCompatibilityError,
    ConfigurationError,
    DataValidationError,
)
from uvdownscaler.inference import WindInference
from uvdownscaler.models.deterministic import DeterministicUNet, build_deterministic_input
from uvdownscaler.models.diffusion import EDMPrecond
from uvdownscaler.training import DeterministicLightningModule, DiffusionLightningModule


def _write_new_static(root: Path, *, sea_value: float | None = None) -> Path:
    """Add a deterministic coast-distance variable to the synthetic static file."""

    source = root / "fj_HR.nc"
    target = root / "fj_HR_new.nc"
    with xr.open_dataset(source) as dataset:
        static = dataset.load()
    mask = np.asarray(static["land_sea_mask"].values)
    distance = np.full(mask.shape, np.nan, dtype=np.float32)
    sea = mask == 0
    distance[sea] = np.linspace(1000.0, 1000.0 + 1000.0 * (sea.sum() - 1), sea.sum())
    if sea_value is not None:
        row, column = np.argwhere(sea)[0]
        distance[row, column] = sea_value
    static["distance_to_coast"] = (("lat", "lon"), distance)
    static.to_netcdf(target, engine="netcdf4")
    return target


def test_new_static_feature_contract_requires_distance() -> None:
    wind = torch.zeros(1, 3, 2, 4, 5)
    terrain = torch.zeros(1, 1, 4, 5)
    mask = torch.ones(1, 1, 4, 5)
    with pytest.raises(ValueError, match="distance is required"):
        build_deterministic_input(wind, terrain, mask, feature_set="terrain-mask-coast-distance-v1")
    distance = torch.zeros_like(mask)
    assert (
        build_deterministic_input(
            wind,
            terrain,
            mask,
            distance,
            feature_set="terrain-mask-coast-distance-v1",
        ).shape[1]
        == 9
    )


def test_land_sea_diffusion_requires_independent_region_mask() -> None:
    model = EDMPrecond(
        sigma_data=1.0,
        condition_channels=11,
        base_channels=4,
        depth=1,
        head_mode="land_sea",
    )
    noisy = torch.zeros(1, 2, 4, 5)
    condition = torch.zeros(1, 11, 4, 5)
    times = torch.zeros(1, 4)
    with pytest.raises(ValueError, match="region_mask is required"):
        model(noisy, torch.ones(1), condition, times)
    with pytest.raises(ValueError, match="matching noisy"):
        model(noisy, torch.ones(1), condition, times, torch.zeros(1, 1, 3, 5))
    output = model(noisy, torch.ones(1), condition, times, torch.zeros(1, 1, 4, 5))
    assert output.shape == noisy.shape


def test_new_distance_is_sea_normalized_and_land_nan_is_zero(
    synthetic_root, project_config
) -> None:
    _write_new_static(synthetic_root)
    project_config.data.static_file = "fj_HR_new.nc"
    project_config.data.static_feature_set = "terrain-mask-coast-distance-v1"
    catalog = NetCDFCatalog(project_config)
    statistics = compute_training_statistics(catalog)
    assert isinstance(statistics.coast_distance, CoastDistanceStatistics)
    sample = UVDownscalerDataset(catalog, "test", statistics)[0]
    mask = sample["mask"][0].numpy()
    distance = sample["distance"][0].numpy()
    assert np.allclose(distance[mask == 1], 0.0)
    assert np.mean(distance[mask == 0]) == pytest.approx(0.0, abs=1e-6)
    assert np.std(distance[mask == 0]) == pytest.approx(1.0, abs=1e-6)
    assert sample["distance"].shape == (1, *catalog.shape)


@pytest.mark.parametrize("bad_value", [-1.0, np.nan, np.inf])
def test_new_distance_rejects_invalid_sea_values(synthetic_root, project_config, bad_value) -> None:
    _write_new_static(synthetic_root, sea_value=bad_value)
    project_config.data.static_file = "fj_HR_new.nc"
    project_config.data.static_feature_set = "terrain-mask-coast-distance-v1"
    with pytest.raises(
        (DataValidationError, ValueError), match=r"distance_to_coast|Distance to coast"
    ):
        NetCDFCatalog(project_config)


def test_old_static_feature_batch_has_no_distance(synthetic_root, project_config) -> None:
    catalog = NetCDFCatalog(project_config)
    statistics = compute_training_statistics(catalog)
    sample = UVDownscalerDataset(catalog, "test", statistics)[0]
    assert "distance" not in sample


def test_new_checkpoint_roundtrip_includes_frozen_input_channels(
    synthetic_root, project_config, tmp_path
) -> None:
    _write_new_static(synthetic_root)
    project_config.data.static_file = "fj_HR_new.nc"
    project_config.data.static_feature_set = "terrain-mask-coast-distance-v1"
    catalog = NetCDFCatalog(project_config)
    statistics = compute_training_statistics(catalog)
    deterministic = DeterministicUNet(base_channels=4, depth=1, input_channels=9)
    diffusion = EDMPrecond(sigma_data=1.0, condition_channels=11, base_channels=4, depth=1)
    path = save_checkpoint_bundle(
        tmp_path / "diffusion.ckpt",
        stage="diffusion",
        model=diffusion,
        config=project_config,
        statistics=statistics,
        latitude=catalog.high_lat,
        longitude=catalog.high_lon,
        residual_statistics=ResidualStatistics(0.0, 0.0, 1.0),
        deterministic_model=deterministic,
    )
    loaded, _, payload = load_checkpoint_bundle(path, "diffusion")
    assert isinstance(loaded, EDMPrecond)
    assert payload["deterministic_model_config"]["input_channels"] == 9
    assert payload["data_contract"]["static_feature_set"] == "terrain-mask-coast-distance-v1"


def test_checkpoint_rejects_unknown_channel_contract(
    project_config, synthetic_root, tmp_path
) -> None:
    catalog = NetCDFCatalog(project_config)
    statistics = compute_training_statistics(catalog)
    model = DeterministicUNet(base_channels=4, depth=1)
    path = save_checkpoint_bundle(
        tmp_path / "model.ckpt",
        stage="deterministic",
        model=model,
        config=project_config,
        statistics=statistics,
        latitude=catalog.high_lat,
        longitude=catalog.high_lon,
    )
    payload = load_checkpoint_payload(path)
    payload["data_contract"]["model_channels"][0] = "unknown"
    corrupt = tmp_path / "corrupt.ckpt"
    torch.save(payload, corrupt)
    with pytest.raises(CheckpointCompatibilityError, match="channel order"):
        load_checkpoint_bundle(corrupt, "deterministic")


def _new_config_with_static(synthetic_root, project_config):
    _write_new_static(synthetic_root)
    project_config.data.static_file = "fj_HR_new.nc"
    project_config.data.static_feature_set = "terrain-mask-coast-distance-v1"
    return project_config


def test_new_checkpoint_fingerprint_is_required_and_detects_file_changes(
    synthetic_root, project_config, tmp_path
) -> None:
    config = _new_config_with_static(synthetic_root, project_config)
    catalog = NetCDFCatalog(config)
    stats = compute_training_statistics(catalog)
    path = save_checkpoint_bundle(
        tmp_path / "new.ckpt",
        stage="deterministic",
        model=DeterministicUNet(base_channels=4, depth=1, input_channels=9),
        config=config,
        statistics=stats,
        latitude=catalog.high_lat,
        longitude=catalog.high_lon,
    )
    for value, label in [(None, "missing"), ("x" * 64, "invalid")]:
        changed = load_checkpoint_payload(path)
        if value is None:
            del changed["data_contract"]["static_fingerprint"]
        else:
            changed["data_contract"]["static_fingerprint"] = value
        candidate = tmp_path / f"{label}.ckpt"
        torch.save(changed, candidate)
        with pytest.raises(CheckpointCompatibilityError, match="static_fingerprint"):
            load_checkpoint_bundle(candidate, "deterministic")

    mutated = tmp_path / "mutated.ckpt"
    changed = load_checkpoint_payload(path)
    changed["data_contract"]["static_fingerprint"] = "0" * 64
    torch.save(changed, mutated)
    with pytest.raises((CheckpointCompatibilityError, ConfigurationError), match="fingerprint"):
        WindInference(
            "deterministic",
            str(mutated),
            torch.device("cpu"),
            {
                "sampler_steps": 2,
                "ensemble_members": 1,
                "seed": 1,
                "sigma_min": 0.01,
                "sigma_max": 1.0,
                "rho": 7.0,
            },
            config,
        )

    with xr.open_dataset(synthetic_root / "fj_HR_new.nc") as dataset:
        changed_static = dataset.load()
    changed_static["distance_to_coast"].values[0, 0] = 12345.0
    changed_static.to_netcdf(synthetic_root / "fj_HR_new.nc", mode="w", engine="netcdf4")
    with pytest.raises(ConfigurationError, match="fingerprint"):
        WindInference(
            "deterministic",
            str(path),
            torch.device("cpu"),
            {
                "sampler_steps": 2,
                "ensemble_members": 1,
                "seed": 1,
                "sigma_min": 0.01,
                "sigma_max": 1.0,
                "rho": 7.0,
            },
            config,
        )


def test_default_new_config_can_load_old_checkpoint_with_old_static_file(
    synthetic_root, project_config, tmp_path
) -> None:
    catalog = NetCDFCatalog(project_config)
    stats = compute_training_statistics(catalog)
    path = save_checkpoint_bundle(
        tmp_path / "old.ckpt",
        stage="deterministic",
        model=DeterministicUNet(base_channels=4, depth=1),
        config=project_config,
        statistics=stats,
        latitude=catalog.high_lat,
        longitude=catalog.high_lon,
    )
    project_config.data.static_feature_set = "terrain-mask-coast-distance-v1"
    inference = WindInference(
        "deterministic",
        str(path),
        torch.device("cpu"),
        {
            "sampler_steps": 2,
            "ensemble_members": 1,
            "seed": 1,
            "sigma_min": 0.01,
            "sigma_max": 1.0,
            "rho": 7.0,
        },
        project_config,
    )
    assert inference.feature_set == "terrain-mask-v1"


def test_legacy_checkpoint_without_new_contract_fields_loads_with_new_defaults(
    synthetic_root, project_config, tmp_path
) -> None:
    catalog = NetCDFCatalog(project_config)
    stats = compute_training_statistics(catalog)
    path = save_checkpoint_bundle(
        tmp_path / "legacy-source.ckpt",
        stage="deterministic",
        model=DeterministicUNet(base_channels=4, depth=1),
        config=project_config,
        statistics=stats,
        latitude=catalog.high_lat,
        longitude=catalog.high_lon,
    )
    payload = load_checkpoint_payload(path)
    for field in (
        "static_feature_set",
        "static_variables",
        "coast_distance_normalization",
        "static_fingerprint",
    ):
        payload["data_contract"].pop(field, None)
    payload["training_statistics"].pop("coast_distance", None)
    legacy_path = tmp_path / "legacy.ckpt"
    torch.save(payload, legacy_path)
    project_config.data.static_feature_set = "terrain-mask-coast-distance-v1"
    inference = WindInference(
        "deterministic",
        str(legacy_path),
        torch.device("cpu"),
        {
            "sampler_steps": 2,
            "ensemble_members": 1,
            "seed": 1,
            "sigma_min": 0.01,
            "sigma_max": 1.0,
            "rho": 7.0,
        },
        project_config,
    )
    assert inference.feature_set == "terrain-mask-v1"


def test_new_diffusion_checkpoint_runs_ensemble_and_uses_nine_channel_frozen_model(
    synthetic_root, project_config, tmp_path
) -> None:
    config = _new_config_with_static(synthetic_root, project_config)
    catalog = NetCDFCatalog(config)
    stats = compute_training_statistics(catalog)
    deterministic = DeterministicUNet(base_channels=4, depth=1, input_channels=9)
    path = save_checkpoint_bundle(
        tmp_path / "diffusion.ckpt",
        stage="diffusion",
        model=EDMPrecond(sigma_data=1.0, condition_channels=11, base_channels=4, depth=1),
        config=config,
        statistics=stats,
        latitude=catalog.high_lat,
        longitude=catalog.high_lon,
        residual_statistics=ResidualStatistics(0.0, 0.0, 1.0),
        deterministic_model=deterministic,
    )
    inference = WindInference(
        "diffusion",
        str(path),
        torch.device("cpu"),
        {
            "sampler_steps": 2,
            "ensemble_members": 1,
            "member_chunk_size": 1,
            "seed": 1,
            "sigma_min": 0.01,
            "sigma_max": 1.0,
            "rho": 7.0,
        },
        config,
    )
    sample = UVDownscalerDataset(catalog, "test", stats)[0]
    batch = {key: value.unsqueeze(0) for key, value in sample.items()}
    members, mean = inference.diffusion_ensemble(batch, members=1, seed=1)
    assert members.shape == (1, 1, 2, *catalog.shape)
    assert mean.shape == (1, 2, *catalog.shape)


def test_lightning_static_contract_is_saved_and_checked(synthetic_root, project_config) -> None:
    config = _new_config_with_static(synthetic_root, project_config)
    stats = compute_training_statistics(NetCDFCatalog(config))
    module = DeterministicLightningModule(config, stats)
    checkpoint: dict[str, object] = {}
    module.on_save_checkpoint(checkpoint)
    assert {"static_feature_set", "model_channels", "static_fingerprint"} <= checkpoint.keys()
    for field in ("static_feature_set", "model_channels", "static_fingerprint"):
        changed = dict(checkpoint)
        changed[field] = "changed"
        with pytest.raises(ConfigurationError, match="incompatible"):
            module.on_load_checkpoint(changed)
    missing = dict(checkpoint)
    del missing["static_fingerprint"]
    with pytest.raises(ConfigurationError, match="incompatible"):
        module.on_load_checkpoint(missing)
    diffusion = DiffusionLightningModule(
        config,
        stats,
        module.model,
        ResidualStatistics(0.0, 0.0, 1.0),
        {"identity": "test"},
    )
    diffusion_checkpoint: dict[str, object] = {}
    diffusion.on_save_checkpoint(diffusion_checkpoint)
    assert {
        "static_feature_set",
        "model_channels",
        "static_fingerprint",
    } <= diffusion_checkpoint.keys()
    changed_diffusion = dict(diffusion_checkpoint)
    changed_diffusion["model_channels"] = []
    with pytest.raises(ConfigurationError, match="incompatible"):
        diffusion.on_load_checkpoint(changed_diffusion)
    old_config = project_config
    old_config.data.static_file = "fj_HR.nc"
    old_config.data.static_feature_set = "terrain-mask-v1"
    old_stats = compute_training_statistics(NetCDFCatalog(old_config))
    old_module = DeterministicLightningModule(old_config, old_stats)
    old_module.on_load_checkpoint({})


def test_sample_loading_rechecks_distance_after_catalog_validation(
    synthetic_root, project_config
) -> None:
    config = _new_config_with_static(synthetic_root, project_config)
    catalog = NetCDFCatalog(config)
    stats = compute_training_statistics(catalog)
    path = synthetic_root / "fj_HR_new.nc"
    with xr.open_dataset(path) as dataset:
        changed = dataset.load()
    mask = np.asarray(changed["land_sea_mask"].values)
    row, column = np.argwhere(mask == 0)[0]
    values = changed["distance_to_coast"].values
    values[row, column] = np.nan
    changed["distance_to_coast"] = (("lat", "lon"), values)
    changed.to_netcdf(path, mode="w", engine="netcdf4")
    with pytest.raises(DataValidationError, match="distance_to_coast"):
        UVDownscalerDataset(catalog, "test", stats)[0]


def test_training_condition_uses_same_nine_channels_as_shared_builder(
    synthetic_root, project_config
) -> None:
    config = _new_config_with_static(synthetic_root, project_config)
    catalog = NetCDFCatalog(config)
    stats = compute_training_statistics(catalog)
    sample = UVDownscalerDataset(catalog, "test", stats)[0]
    batch = {key: value.unsqueeze(0) for key, value in sample.items()}
    module = DeterministicLightningModule(config, stats)
    training_condition = module._model_input(batch)
    shared_condition = build_deterministic_input(
        batch["wind"],
        batch["terrain"],
        batch["mask"],
        batch["distance"],
        feature_set="terrain-mask-coast-distance-v1",
    )
    torch.testing.assert_close(training_condition, shared_condition)
    assert training_condition.shape[1] == 9
