from __future__ import annotations

import torch

from uvdownscaler.config import ProjectConfig
from uvdownscaler.data import (
    NetCDFCatalog,
    ResidualStatistics,
    UVDownscalerDataset,
    compute_training_statistics,
)
from uvdownscaler.models.deterministic import (
    DeterministicUNet,
    compose_deterministic,
    deterministic_loss,
)
from uvdownscaler.models.diffusion import EDMPrecond, edm_schedule, sample_heun
from uvdownscaler.training import (
    DeterministicLightningModule,
    DiffusionLightningModule,
    UVDataModule,
    residual_computation_device,
)


def test_unet_non_divisible_shapes_backward_and_hard_selection() -> None:
    model = DeterministicUNet(base_channels=4, depth=3)
    inputs = torch.randn(2, 8, 17, 19, requires_grad=True)
    time_features = torch.tensor([[0.0, 1.0, 0.0, 1.0], [0.5, 0.5, 0.25, 0.75]], requires_grad=True)
    initial_output = model(inputs, time_features)
    torch.testing.assert_close(initial_output, model(inputs, time_features.detach()))
    torch.testing.assert_close(initial_output, model(inputs, time_features.detach().flip(0)))
    with torch.no_grad():
        for film_layer in model.backbone.film_layers:
            film_layer.projection.weight.normal_(mean=0.0, std=0.02)
    output = model(inputs, time_features)
    other_time = model(inputs, time_features.detach().flip(0))
    assert output.shape == (2, 4, 17, 19)
    assert not torch.allclose(output, other_time)
    mask = torch.zeros(2, 1, 17, 19)
    mask[:, :, :, 9:] = 1.0
    baseline = torch.zeros(2, 2, 17, 19)
    forced = torch.zeros_like(output)
    forced[:, :2] = 11.0
    forced[:, 2:] = 22.0
    composed = compose_deterministic(baseline, forced, mask)
    assert torch.all(composed[:, :, :, :9] == 22.0)
    assert torch.all(composed[:, :, :, 9:] == 11.0)
    target = torch.randn(2, 2, 17, 19)
    loss, land_loss, sea_loss = deterministic_loss(output, target, mask, gradient_weight=0.1)
    loss.backward()
    assert torch.isfinite(land_loss) and torch.isfinite(sea_loss)
    assert inputs.grad is not None and torch.isfinite(inputs.grad).all()
    assert time_features.grad is not None and torch.isfinite(time_features.grad).all()
    assert any(
        parameter.grad is not None and parameter.grad.abs().sum() > 0
        for parameter in model.backbone.time_mlp.parameters()
    )


def test_edm_schedule_precondition_and_heun_reproducibility() -> None:
    sigmas = edm_schedule(0.002, 80.0, 7.0, 18)
    assert torch.isclose(sigmas[0], torch.tensor(80.0))
    assert torch.isclose(sigmas[-2], torch.tensor(0.002))
    assert sigmas[-1] == 0
    model = EDMPrecond(sigma_data=1.5, base_channels=4, depth=1)
    with torch.no_grad():
        for film_layer in model.net.film_layers:
            film_layer.projection.weight.normal_(mean=0.0, std=0.02)
    noisy = torch.randn(2, 2, 7, 9)
    condition = torch.randn(2, 10, 7, 9)
    sigma = torch.tensor([0.1, 2.0])
    time_features = torch.tensor([[0.0, 1.0, 0.0, 1.0], [0.5, 0.5, 0.25, 0.75]], requires_grad=True)
    prediction = model(noisy, sigma, condition, time_features)
    assert prediction.shape == noisy.shape
    assert torch.isfinite(prediction).all()
    prediction.square().mean().backward()
    assert time_features.grad is not None and torch.isfinite(time_features.grad).all()
    first = sample_heun(
        model,
        condition,
        members=3,
        steps=3,
        sigma_min=0.01,
        sigma_max=2.0,
        rho=7.0,
        seed=42,
        time_features=time_features.detach(),
    )
    second = sample_heun(
        model,
        condition,
        members=3,
        steps=3,
        sigma_min=0.01,
        sigma_max=2.0,
        rho=7.0,
        seed=42,
        time_features=time_features.detach(),
    )
    chunked = sample_heun(
        model,
        condition,
        members=3,
        steps=3,
        sigma_min=0.01,
        sigma_max=2.0,
        rho=7.0,
        seed=42,
        time_features=time_features.detach(),
        member_chunk_size=2,
    )
    next_batch = sample_heun(
        model,
        condition,
        members=3,
        steps=3,
        sigma_min=0.01,
        sigma_max=2.0,
        rho=7.0,
        seed=43,
        time_features=time_features.detach(),
    )
    other_times = sample_heun(
        model,
        condition,
        members=3,
        steps=3,
        sigma_min=0.01,
        sigma_max=2.0,
        rho=7.0,
        seed=42,
        time_features=time_features.detach().flip(0),
    )
    assert first.shape == (3, 2, 2, 7, 9)
    assert torch.equal(first, second)
    torch.testing.assert_close(first, chunked, rtol=1e-5, atol=1e-6)
    assert not torch.allclose(first, next_batch)
    assert not torch.allclose(first, other_times)


def test_real_dataset_deterministic_and_diffusion_training_steps(
    project_config: ProjectConfig,
) -> None:
    catalog = NetCDFCatalog(project_config)
    statistics = compute_training_statistics(catalog)
    dataset = UVDownscalerDataset(catalog, "train", statistics)
    batch = torch.utils.data.default_collate([dataset[0], dataset[1]])

    deterministic_module = DeterministicLightningModule(project_config, statistics)
    deterministic_loss = deterministic_module.training_step(batch, 0)
    deterministic_loss.backward()
    assert any(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in deterministic_module.parameters()
    )

    diffusion_module = DiffusionLightningModule(
        project_config,
        statistics,
        DeterministicUNet(base_channels=4, depth=2),
        ResidualStatistics(0.0, 0.0, 1.0),
    )
    diffusion_loss = diffusion_module.training_step(batch, 0)
    diffusion_loss.backward()
    assert any(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in diffusion_module.denoiser.parameters()
    )
    assert all(parameter.grad is None for parameter in diffusion_module.deterministic.parameters())


def test_residual_statistics_device_follows_configuration(
    project_config: ProjectConfig, monkeypatch
) -> None:
    monkeypatch.setenv("LOCAL_RANK", "1")
    project_config.training.accelerator = "cpu"
    assert residual_computation_device(project_config) == torch.device("cpu")
    project_config.training.accelerator = "gpu"
    monkeypatch.setenv("LOCAL_RANK", "0")
    assert residual_computation_device(project_config) == torch.device("cuda:0")
    monkeypatch.setenv("LOCAL_RANK", "1")
    assert residual_computation_device(project_config) == torch.device("cuda:1")
    monkeypatch.delenv("LOCAL_RANK")
    assert residual_computation_device(project_config) == torch.device("cuda:0")


def test_validation_metrics_synchronize_across_ranks(
    project_config: ProjectConfig, monkeypatch
) -> None:
    catalog = NetCDFCatalog(project_config)
    statistics = compute_training_statistics(catalog)
    dataset = UVDownscalerDataset(catalog, "train", statistics)
    batch = torch.utils.data.default_collate([dataset[0], dataset[1]])

    deterministic = DeterministicLightningModule(project_config, statistics)
    deterministic_calls: list[tuple[str, dict[str, torch.Tensor | bool | int]]] = []

    def capture_deterministic(name: str, value: torch.Tensor, **kwargs) -> None:
        del value
        deterministic_calls.append((name, kwargs))

    monkeypatch.setattr(deterministic, "log", capture_deterministic)
    deterministic.validation_step(batch, 0)
    assert {name for name, _ in deterministic_calls} == {
        "val_loss",
        "val_normalized_rmse",
    }
    assert all(kwargs.get("sync_dist") is True for _, kwargs in deterministic_calls)

    diffusion = DiffusionLightningModule(
        project_config,
        statistics,
        DeterministicUNet(base_channels=4, depth=2),
        ResidualStatistics(0.0, 0.0, 1.0),
    )
    diffusion_calls: list[tuple[str, dict[str, torch.Tensor | bool | int]]] = []

    def capture_diffusion(name: str, value: torch.Tensor, **kwargs) -> None:
        del value
        diffusion_calls.append((name, kwargs))

    monkeypatch.setattr(diffusion, "log", capture_diffusion)
    diffusion.validation_step(batch, 0)
    assert [name for name, _ in diffusion_calls] == ["val_loss"]
    assert diffusion_calls[0][1].get("sync_dist") is True


def test_diffusion_data_module_uses_independent_batch_size(
    project_config: ProjectConfig,
) -> None:
    catalog = NetCDFCatalog(project_config)
    statistics = compute_training_statistics(catalog)
    project_config.diffusion.train_batch_size = 2
    data_module = UVDataModule(
        project_config,
        statistics,
        batch_size=project_config.diffusion.train_batch_size,
    )
    data_module.setup("fit")
    assert data_module.train_dataloader().batch_size == 2
    assert data_module.val_dataloader().batch_size == 2
