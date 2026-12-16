from __future__ import annotations

import math
from pathlib import Path
from typing import Any, cast

import lightning as L
import pytest
import torch
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint, TQDMProgressBar
from lightning.pytorch.utilities.types import OptimizerLRSchedulerConfig
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

import uvdownscaler.models.deterministic as deterministic_models
from uvdownscaler.cli import _parse_overrides
from uvdownscaler.config import ProjectConfig, load_config
from uvdownscaler.data import (
    NetCDFCatalog,
    ResidualStatistics,
    TrainingStatistics,
    UVDownscalerDataset,
    compute_training_statistics,
)
from uvdownscaler.errors import DataValidationError
from uvdownscaler.models.deterministic import (
    DeterministicUNet,
    compose_deterministic,
    deterministic_loss,
    deterministic_loss_breakdown,
    sea_high_wind_speed_loss,
    wind_component_loss,
    wind_direction_loss,
    wind_speed_loss,
    wind_vector_loss,
)
from uvdownscaler.models.diffusion import EDMPrecond, edm_schedule, sample_heun
from uvdownscaler.training import (
    DeterministicLightningModule,
    DiffusionLightningModule,
    UVDataModule,
    _make_trainer,
    _optimizer_and_scheduler,
    residual_computation_device,
    train_stage,
    unnormalize_wind,
)


def test_trainer_uses_configured_logging_intervals(project_config: ProjectConfig) -> None:
    project_config.training.log_every_n_steps = 13
    project_config.training.progress_bar_refresh_rate = 7
    trainer = _make_trainer(project_config, "deterministic")
    trainer_attributes = cast(Any, trainer)

    assert trainer_attributes.log_every_n_steps == 13
    progress_callbacks = [
        callback
        for callback in trainer_attributes.callbacks
        if isinstance(callback, TQDMProgressBar)
    ]
    assert len(progress_callbacks) == 1
    assert progress_callbacks[0].refresh_rate == 7


def test_stage_specific_callbacks_monitor_selection_metrics(
    project_config: ProjectConfig,
) -> None:
    deterministic_trainer = cast(Any, _make_trainer(project_config, "deterministic"))
    diffusion_trainer = cast(Any, _make_trainer(project_config, "diffusion"))

    for trainer, monitor, filename in (
        (
            deterministic_trainer,
            "val_vector_rmse",
            "deterministic-best-{epoch:03d}-{val_vector_rmse:.5f}",
        ),
        (
            diffusion_trainer,
            "val_loss",
            "diffusion-best-{epoch:03d}-{val_loss:.5f}",
        ),
    ):
        early_stopping = [
            callback for callback in trainer.callbacks if isinstance(callback, EarlyStopping)
        ]
        checkpoints = [
            callback for callback in trainer.callbacks if isinstance(callback, ModelCheckpoint)
        ]
        assert len(early_stopping) == 1
        assert len(checkpoints) == 1
        assert early_stopping[0].monitor == monitor
        assert early_stopping[0].mode == "min"
        assert checkpoints[0].monitor == monitor
        assert checkpoints[0].mode == "min"
        assert checkpoints[0].filename == filename


def _wind_vectors(angles_degrees: list[float], speeds: list[float]) -> torch.Tensor:
    values = [
        [speed * math.cos(math.radians(angle)), speed * math.sin(math.radians(angle))]
        for angle, speed in zip(angles_degrees, speeds, strict=True)
    ]
    return torch.tensor(values, dtype=torch.float32).T.reshape(1, 2, 1, -1)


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


def test_scale_residual_head_zero_initialization_and_composition() -> None:
    model = DeterministicUNet(base_channels=4, depth=2, deterministic_head_mode="scale_residual")
    inputs = torch.randn(1, 8, 9, 11)
    times = torch.randn(1, 4)
    output = model(inputs, times)
    assert output.shape == (1, 6, 9, 11)
    torch.testing.assert_close(output[:, 4:], torch.zeros_like(output[:, 4:]))
    baseline = torch.randn(1, 2, 9, 11)
    mask = torch.zeros(1, 1, 9, 11)
    mask[..., 3:] = 1
    composed = compose_deterministic(baseline, output, mask, head_mode="scale_residual")
    torch.testing.assert_close(
        composed, baseline + torch.where(mask > 0.5, output[:, :2], output[:, 2:4])
    )


def test_sea_scale_residual_head_composes_land_and_sea_with_five_channels() -> None:
    model = DeterministicUNet(
        base_channels=4, depth=2, deterministic_head_mode="sea_scale_residual"
    )
    output = model(torch.randn(1, 8, 9, 11), torch.randn(1, 4))
    assert output.shape == (1, 5, 9, 11)
    torch.testing.assert_close(output[:, 4:], torch.zeros_like(output[:, 4:]))
    baseline = torch.ones(1, 2, 1, 4)
    prediction = torch.tensor(
        [
            [
                [[2.0, 3.0, 4.0, 5.0]],
                [[6.0, 7.0, 8.0, 9.0]],
                [[10.0, 11.0, 12.0, 13.0]],
                [[14.0, 15.0, 16.0, 17.0]],
                [[0.5, 0.5, 0.5, 0.5]],
            ]
        ]
    )
    mask = torch.tensor([[[[1.0, 1.0, 0.0, 0.0]]]])
    composed = compose_deterministic(baseline, prediction, mask, head_mode="sea_scale_residual")
    torch.testing.assert_close(
        composed, torch.tensor([[[[3.0, 4.0, 13.5, 14.5]], [[7.0, 8.0, 17.5, 18.5]]]])
    )


def test_sea_scale_residual_regularizers_only_use_sea_and_are_differentiable() -> None:
    prediction = torch.zeros(1, 5, 1, 2, requires_grad=True)
    prediction.data[:, 0, 0, 0] = 1.0
    prediction.data[:, 4, 0, 1] = 0.5
    baseline = torch.ones(1, 2, 1, 2)
    target = torch.zeros_like(baseline)
    mask = torch.tensor([[[[1.0, 0.0]]]])
    breakdown = deterministic_loss_breakdown(
        prediction,
        target,
        mask,
        baseline=baseline,
        head_mode="sea_scale_residual",
        residual_orthogonality_weight=1.0,
        scale_identity_weight=1.0,
    )
    assert breakdown.land_scale_mean.item() == pytest.approx(1.0)
    assert breakdown.land_scale_std.item() == pytest.approx(0.0)
    assert breakdown.residual_orthogonality_raw.item() == pytest.approx(0.0)
    assert breakdown.scale_identity_raw.item() == pytest.approx(0.125)
    without_regularizers = deterministic_loss_breakdown(
        prediction.detach(), target, mask, baseline=baseline, head_mode="sea_scale_residual"
    )
    torch.testing.assert_close(breakdown.land, without_regularizers.land)
    assert breakdown.total.item() == pytest.approx(breakdown.base.item() + 0.125)
    breakdown.total.backward()
    assert prediction.grad is not None and torch.isfinite(prediction.grad).all()


@pytest.mark.parametrize("mask_value", [0.0, 1.0])
def test_sea_scale_residual_single_region_and_zero_baseline(mask_value: float) -> None:
    prediction = torch.zeros(1, 5, 2, 2, requires_grad=True)
    prediction.data[:, 4] = 0.5
    baseline = torch.zeros(1, 2, 2, 2)
    target = torch.ones_like(baseline)
    mask = torch.full((1, 1, 2, 2), mask_value)
    composed = compose_deterministic(baseline, prediction, mask, head_mode="sea_scale_residual")
    torch.testing.assert_close(composed, torch.zeros_like(composed))
    loss = deterministic_loss_breakdown(
        prediction, target, mask, baseline=baseline, head_mode="sea_scale_residual"
    ).total
    loss.backward()
    assert prediction.grad is not None and torch.isfinite(prediction.grad).all()


def test_sea_scale_residual_rejects_wrong_channel_count() -> None:
    with pytest.raises(ValueError, match="5 channels"):
        compose_deterministic(
            torch.zeros(1, 2, 2, 2),
            torch.zeros(1, 4, 2, 2),
            torch.zeros(1, 1, 2, 2),
            head_mode="sea_scale_residual",
        )


def test_sea_scale_residual_nonzero_sea_orthogonality_has_half_region_weight() -> None:
    prediction = torch.zeros(1, 5, 1, 2)
    prediction[:, 2, :, 1] = 1.0
    baseline = torch.ones(1, 2, 1, 2)
    mask = torch.tensor([[[[1.0, 0.0]]]])
    breakdown = deterministic_loss_breakdown(
        prediction,
        torch.zeros_like(baseline),
        mask,
        baseline=baseline,
        head_mode="sea_scale_residual",
        residual_orthogonality_weight=2.0,
    )
    # The region value is 0.5, and the total uses the original 0.5 sea weight.
    assert breakdown.residual_orthogonality_raw.item() == pytest.approx(0.25)
    assert breakdown.residual_orthogonality.item() == pytest.approx(0.5)


def test_sea_scale_residual_head_parameters_receive_nonzero_gradients() -> None:
    model = DeterministicUNet(
        base_channels=4, depth=2, deterministic_head_mode="sea_scale_residual"
    )
    inputs = torch.randn(1, 8, 9, 11)
    output = model(inputs, torch.zeros(1, 4))
    baseline = torch.ones(1, 2, 9, 11)
    target = torch.zeros_like(baseline)
    mask = torch.zeros(1, 1, 9, 11)
    loss = deterministic_loss_breakdown(
        output,
        target,
        mask,
        baseline=baseline,
        head_mode="sea_scale_residual",
    ).total
    loss.backward()
    assert model.sea_scale_head is not None
    assert model.sea_scale_head.weight.grad is not None
    assert model.sea_scale_head.bias.grad is not None
    assert model.sea_scale_head.weight.grad.abs().sum() > 0
    assert model.sea_scale_head.bias.grad.abs().sum() > 0


def test_scale_residual_regularizers_are_finite_and_differentiable() -> None:
    prediction = torch.randn(2, 6, 5, 7, requires_grad=True)
    baseline = torch.randn(2, 2, 5, 7)
    target = torch.randn_like(baseline)
    mask = torch.zeros(2, 1, 5, 7)
    mask[:, :, :, :3] = 1
    breakdown = deterministic_loss_breakdown(
        prediction,
        target,
        mask,
        baseline=baseline,
        head_mode="scale_residual",
        residual_orthogonality_weight=0.01,
        scale_identity_weight=0.001,
    )
    assert torch.isfinite(breakdown.total)
    breakdown.total.backward()
    assert prediction.grad is not None
    assert torch.isfinite(prediction.grad).all()


def test_scale_residual_orthogonality_values_and_empty_region_statistics() -> None:
    baseline = torch.tensor([[[[3.0]], [[4.0]]]])
    prediction = torch.zeros(1, 6, 1, 1)
    prediction[:, 0, 0, 0] = 3.0
    prediction[:, 4, 0, 0] = 0.5
    mask = torch.ones(1, 1, 1, 1)
    orthogonal = deterministic_loss_breakdown(
        prediction, torch.zeros_like(baseline), mask, baseline=baseline, head_mode="scale_residual"
    )
    assert orthogonal.residual_orthogonality_raw.item() == pytest.approx(1.62)
    assert orthogonal.land_scale_mean.item() == pytest.approx(1.5)
    # Empty regions are represented by finite zero-valued diagnostics.
    assert orthogonal.sea_scale_mean.item() == pytest.approx(0.0)
    assert torch.isfinite(orthogonal.sea_scale_std)
    prediction[:, 0] = torch.tensor([[-4.0]])
    prediction[:, 1] = torch.tensor([[3.0]])
    perpendicular = deterministic_loss_breakdown(
        prediction, torch.zeros_like(baseline), mask, baseline=baseline, head_mode="scale_residual"
    )
    assert perpendicular.residual_orthogonality_raw.item() == pytest.approx(0.0)


def test_scale_residual_heads_receive_nonzero_gradients_with_zero_baseline() -> None:
    model = DeterministicUNet(base_channels=4, depth=2, deterministic_head_mode="scale_residual")
    inputs = torch.randn(1, 8, 9, 11)
    output = model(inputs, torch.zeros(1, 4))
    baseline = torch.zeros(1, 2, 9, 11)
    target = torch.ones_like(baseline)
    mask = torch.ones(1, 1, 9, 11)
    loss = deterministic_loss_breakdown(
        output, target, mask, baseline=baseline, head_mode="scale_residual"
    ).total
    loss.backward()
    assert model.land_head.weight.grad is not None
    assert model.land_head.weight.grad.abs().sum() > 0
    assert model.land_scale_head is not None
    assert model.land_scale_head.weight.grad is not None
    assert torch.isfinite(model.land_scale_head.weight.grad).all()


def test_zero_physical_weights_match_legacy_deterministic_loss_exactly() -> None:
    generator = torch.Generator().manual_seed(7)
    residual_prediction = torch.randn(2, 4, 5, 7, generator=generator)
    residual_target = torch.randn(2, 2, 5, 7, generator=generator)
    mask = (torch.rand(2, 1, 5, 7, generator=generator) > 0.5).float()

    land_expected = wind_component_loss(
        residual_prediction[:, :2], residual_target, mask[:, :1], 0.1
    )
    sea_expected = wind_component_loss(
        residual_prediction[:, 2:], residual_target, 1.0 - mask[:, :1], 0.1
    )
    total_expected = 0.5 * (land_expected + sea_expected)
    total, land, sea = deterministic_loss(
        residual_prediction,
        residual_target,
        mask,
        gradient_weight=0.1,
        direction_loss_weight=0.0,
        speed_loss_weight=0.0,
    )
    assert torch.equal(total, total_expected)
    assert torch.equal(land, land_expected)
    assert torch.equal(sea, sea_expected)


def test_wind_direction_loss_handles_circular_geometry_and_truth_speed_mask() -> None:
    validity = torch.ones(1, 1, 1, 1)
    same_direction = wind_direction_loss(
        _wind_vectors([0.0], [2.0]),
        _wind_vectors([0.0], [5.0]),
        validity,
    )
    opposite_direction = wind_direction_loss(
        _wind_vectors([0.0], [2.0]),
        _wind_vectors([180.0], [5.0]),
        validity,
    )
    wrapped_direction = wind_direction_loss(
        _wind_vectors([1.0], [2.0]),
        _wind_vectors([359.0], [5.0]),
        validity,
    )
    assert same_direction == 0.0
    assert opposite_direction == pytest.approx(2.0, abs=1e-6)
    assert wrapped_direction == pytest.approx(1.0 - math.cos(math.radians(2.0)), abs=1e-6)

    below_threshold = wind_direction_loss(
        _wind_vectors([0.0, 0.0], [2.0, 2.0]),
        _wind_vectors([180.0, 0.0], [0.49, 5.0]),
        torch.tensor([1.0, 1.0]).view(1, 1, 1, 2),
        min_speed_mps=0.5,
    )
    assert below_threshold == 0.0

    speed_weighted = wind_direction_loss(
        _wind_vectors([0.0, 0.0], [2.0, 2.0]),
        _wind_vectors([0.0, 180.0], [1.0, 3.0]),
        torch.ones(1, 1, 1, 2),
    )
    assert speed_weighted == pytest.approx(1.5, abs=1e-6)


def test_wind_direction_loss_without_valid_cells_is_finite_and_differentiable() -> None:
    prediction = _wind_vectors([0.0, 90.0], [2.0, 3.0]).requires_grad_()
    target = _wind_vectors([180.0, 0.0], [0.1, 0.2])
    loss = wind_direction_loss(
        prediction,
        target,
        torch.ones(1, 1, 1, 2),
        min_speed_mps=0.5,
    )
    assert torch.isfinite(loss)
    assert loss == 0.0
    loss.backward()
    assert prediction.grad is not None
    assert torch.isfinite(prediction.grad).all()


def test_physical_wind_losses_mixed_precision_and_zero_vector_are_finite() -> None:
    prediction = torch.tensor(
        [[[[0.0, 2.0]], [[0.0, 0.0]]]], dtype=torch.float16, requires_grad=True
    )
    target = _wind_vectors([180.0, 0.0], [5.0, 1.0])
    validity = torch.ones(1, 1, 1, 2)
    for loss_function in (wind_direction_loss, wind_speed_loss):
        loss = loss_function(prediction, target, validity)
        assert torch.isfinite(loss)
        loss.backward(retain_graph=True)
        assert prediction.grad is not None
        assert torch.isfinite(prediction.grad).all()


def test_wind_speed_loss_matches_masked_smooth_l1_in_physical_units() -> None:
    prediction = _wind_vectors([0.0, 0.0], [2.0, 5.0])
    target = _wind_vectors([0.0, 0.0], [1.0, 2.0])
    both = wind_speed_loss(prediction, target, torch.ones(1, 1, 1, 2))
    first_only = wind_speed_loss(
        prediction,
        target,
        torch.tensor([1.0, 0.0]).view(1, 1, 1, 2),
    )
    assert both == pytest.approx(1.5, abs=1e-6)
    assert first_only == pytest.approx(0.5, abs=1e-6)


def test_sea_high_wind_speed_loss_smoothstep_and_empty_gradient() -> None:
    prediction = torch.tensor([[[[9.0, 9.0, 9.0, 9.0]], [[0.0, 0.0, 0.0, 0.0]]]])
    target = torch.tensor([[[[8.0, 10.0, 12.0, 14.0]], [[0.0, 0.0, 0.0, 0.0]]]])
    validity = torch.ones(1, 1, 1, 4)
    result = sea_high_wind_speed_loss(
        prediction, target, validity, start_mps=8.0, full_weight_mps=12.0, scale_mps=2.0
    )
    # t=(speed-8)/(12-8): endpoints are 0/1 and the midpoint has weight 0.5.
    weights = torch.tensor([0.0, 0.5, 1.0, 1.0])
    expected = (weights * torch.tensor([1.0, 1.0, 9.0, 25.0])).sum() / (weights.sum() * 4.0)
    assert result.item() == pytest.approx(expected.item())
    masked = sea_high_wind_speed_loss(
        prediction,
        target,
        torch.tensor([[[[1.0, 0.0, 1.0, 1.0]]]]),
        start_mps=8.0,
        full_weight_mps=12.0,
        scale_mps=2.0,
    )
    masked_expected = (weights[[0, 2, 3]] * torch.tensor([1.0, 9.0, 25.0])).sum() / (
        weights[[0, 2, 3]].sum() * 4.0
    )
    assert masked.item() == pytest.approx(masked_expected.item())
    zero_prediction = torch.zeros_like(prediction, requires_grad=True)
    zero = sea_high_wind_speed_loss(
        zero_prediction,
        target,
        torch.zeros_like(validity),
        start_mps=8.0,
        full_weight_mps=12.0,
        scale_mps=2.0,
    )
    assert zero.item() == 0.0
    zero.backward()
    assert zero_prediction.grad is not None
    assert torch.isfinite(zero_prediction.grad).all()


def test_wind_vector_loss_matches_masked_physical_squared_error() -> None:
    prediction = _wind_vectors([0.0, 0.0], [3.0, 10.0])
    target = _wind_vectors([0.0, 0.0], [1.0, 4.0])
    validity = torch.tensor([1.0, 0.0]).view(1, 1, 1, 2)

    loss = wind_vector_loss(prediction, target, validity, scale_mps=2.0)
    sea_loss = wind_vector_loss(prediction, target, 1.0 - validity, scale_mps=2.0)

    assert loss == pytest.approx(1.0, abs=1e-6)
    assert sea_loss == pytest.approx(9.0, abs=1e-6)


def test_deterministic_breakdown_combines_land_sea_and_physical_terms() -> None:
    mask = torch.tensor([1.0, 0.0]).view(1, 1, 1, 2)
    residual_prediction = torch.tensor([1.0, 0.0, 0.0, 4.0]).view(1, 4, 1, 1).repeat(1, 1, 1, 2)
    residual_target = torch.zeros(1, 2, 1, 2)
    physical_prediction = _wind_vectors([0.0, 0.0], [2.0, 5.0])
    physical_target = _wind_vectors([10.0, 20.0], [1.0, 2.0])
    direction_weight = 0.5
    speed_weight = 0.2
    vector_weight = 0.3
    vector_scale_mps = 4.0

    breakdown = deterministic_loss_breakdown(
        residual_prediction,
        residual_target,
        mask,
        gradient_weight=0.0,
        vector_loss_weight=vector_weight,
        direction_loss_weight=direction_weight,
        speed_loss_weight=speed_weight,
        vector_scale_mps=vector_scale_mps,
        physical_prediction=physical_prediction,
        physical_target=physical_target,
    )
    land_base = F.smooth_l1_loss(
        residual_prediction[:, :2, :, :1], residual_target[:, :, :, :1], reduction="mean"
    )
    sea_base = F.smooth_l1_loss(
        residual_prediction[:, 2:, :, 1:], residual_target[:, :, :, 1:], reduction="mean"
    )
    land_direction = 1.0 - math.cos(math.radians(10.0))
    sea_direction = 1.0 - math.cos(math.radians(20.0))
    land_speed = 0.5
    sea_speed = 2.5
    land_valid = mask[:, :1]
    sea_valid = 1.0 - land_valid
    land_vector = wind_vector_loss(
        physical_prediction, physical_target, land_valid, vector_scale_mps
    )
    sea_vector = wind_vector_loss(physical_prediction, physical_target, sea_valid, vector_scale_mps)
    expected_land = (
        land_base
        + vector_weight * land_vector
        + direction_weight * land_direction
        + speed_weight * land_speed
    )
    expected_sea = (
        sea_base
        + vector_weight * sea_vector
        + direction_weight * sea_direction
        + speed_weight * sea_speed
    )
    expected_total = 0.5 * (expected_land + expected_sea)
    assert breakdown.land == pytest.approx(float(expected_land), abs=1e-6)
    assert breakdown.sea == pytest.approx(float(expected_sea), abs=1e-6)
    assert breakdown.total == pytest.approx(float(expected_total), abs=1e-6)
    assert breakdown.base == pytest.approx(float(0.5 * (land_base + sea_base)), abs=1e-6)
    assert breakdown.vector == pytest.approx(
        vector_weight * 0.5 * (land_vector + sea_vector), abs=1e-6
    )
    assert breakdown.direction == pytest.approx(
        direction_weight * 0.5 * (land_direction + sea_direction), abs=1e-6
    )
    assert breakdown.speed == pytest.approx(speed_weight * 0.5 * (land_speed + sea_speed), abs=1e-6)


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


def test_diffusion_land_sea_heads_gate_and_receive_region_gradients() -> None:
    model = EDMPrecond(sigma_data=1.5, base_channels=4, depth=1, head_mode="land_sea")
    condition = torch.zeros(1, 10, 5, 7)
    condition[:, 7, :, :3] = 0.5
    condition[:, 7, :, 3:] = 0.5001
    noisy = torch.ones(1, 2, 5, 7)
    times = torch.zeros(1, 4)
    output_layer = model.net.output
    assert output_layer.bias is not None
    with torch.no_grad():
        output_layer.weight.zero_()
        output_layer.bias.copy_(torch.tensor([1.0, 2.0, 3.0, 4.0]))
    region_mask = torch.ones(1, 1, 5, 7)
    region_mask[:, :, :, :3] = 0.0
    output = model(noisy, torch.ones(1), condition, times, region_mask)
    assert output.shape == noisy.shape
    c_skip = 1.5**2 / (1.0 + 1.5**2)
    c_out = 1.5 / (1.0 + 1.5**2) ** 0.5
    sea_expected = (torch.tensor([3.0, 4.0]) * c_out).view(1, 2, 1, 1).expand(1, 2, 5, 3)
    sea_expected = sea_expected + c_skip * noisy[..., :, :3]
    land_expected = (torch.tensor([1.0, 2.0]) * c_out).view(1, 2, 1, 1).expand(1, 2, 5, 4)
    land_expected = land_expected + c_skip * noisy[..., :, 3:]
    torch.testing.assert_close(output[..., :, :3], sea_expected)
    torch.testing.assert_close(output[..., :, 3:], land_expected)
    output[..., :, :3].sum().backward(retain_graph=True)
    sea_grad = output_layer.bias.grad
    assert sea_grad is not None
    assert torch.count_nonzero(sea_grad[:2]) == 0
    assert torch.count_nonzero(sea_grad[2:]) > 0
    output_layer.zero_grad(set_to_none=True)
    output[..., :, 3:].sum().backward()
    land_grad = output_layer.bias.grad
    assert land_grad is not None
    assert torch.count_nonzero(land_grad[:2]) > 0
    assert torch.count_nonzero(land_grad[2:]) == 0


def test_diffusion_land_sea_heun_member_chunk_stability() -> None:
    model = EDMPrecond(sigma_data=1.0, base_channels=4, depth=1, head_mode="land_sea")
    condition = torch.randn(2, 10, 5, 7)
    time_features = torch.randn(2, 4)
    region_mask = torch.randint(0, 2, (2, 1, 5, 7), dtype=torch.float32)
    first = sample_heun(
        model,
        condition,
        members=3,
        steps=3,
        sigma_min=0.01,
        sigma_max=2.0,
        rho=7.0,
        seed=123,
        time_features=time_features,
        region_mask=region_mask,
    )
    chunked = sample_heun(
        model,
        condition,
        members=3,
        steps=3,
        sigma_min=0.01,
        sigma_max=2.0,
        rho=7.0,
        seed=123,
        time_features=time_features,
        member_chunk_size=2,
        region_mask=region_mask,
    )
    torch.testing.assert_close(first, chunked)


def test_real_dataset_deterministic_and_diffusion_training_steps(
    project_config: ProjectConfig, monkeypatch
) -> None:
    project_config.deterministic.direction_loss_weight = 0.05
    project_config.deterministic.speed_loss_weight = 0.1
    catalog = NetCDFCatalog(project_config)
    statistics = compute_training_statistics(catalog)
    dataset = UVDownscalerDataset(catalog, "train", statistics)
    batch = torch.utils.data.default_collate([dataset[0], dataset[1]])

    deterministic_module = DeterministicLightningModule(project_config, statistics)
    training_calls: list[tuple[str, torch.Tensor]] = []

    def capture_training_log(name: str, value: torch.Tensor, **kwargs) -> None:
        del kwargs
        training_calls.append((name, value))

    monkeypatch.setattr(deterministic_module, "log", capture_training_log)
    deterministic_loss = deterministic_module.training_step(batch, 0)
    deterministic_loss.backward()
    assert {name for name, _ in training_calls} == {
        "train_loss",
        "train_land_loss",
        "train_sea_loss",
        "train_base_loss",
        "train_vector_loss",
        "train_direction_loss",
        "train_speed_loss",
        "train_sea_high_wind_speed_loss",
    }
    logged = {name: value for name, value in training_calls}
    assert logged["train_direction_loss"] > 0
    assert logged["train_speed_loss"] > 0
    assert logged["train_vector_loss"] > 0
    assert float(logged["train_loss"].detach()) == pytest.approx(
        float(
            (
                logged["train_base_loss"]
                + logged["train_vector_loss"]
                + logged["train_direction_loss"]
                + logged["train_speed_loss"]
                + 0.5 * logged["train_sea_high_wind_speed_loss"]
            ).detach()
        )
    )
    assert any(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in deterministic_module.parameters()
    )
    training_calls.clear()
    project_config.deterministic.direction_loss_weight = 0.0
    project_config.deterministic.speed_loss_weight = 0.0
    project_config.deterministic.vector_loss_weight = 0.0
    project_config.deterministic.sea_high_wind_speed_loss_weight = 0.0
    zero_weight_loss = deterministic_module.training_step(batch, 0)
    logged = {name: value for name, value in training_calls}
    assert logged["train_vector_loss"] == 0.0
    assert logged["train_direction_loss"] == 0.0
    assert logged["train_speed_loss"] == 0.0
    assert logged["train_sea_high_wind_speed_loss"] == 0.0
    assert torch.equal(zero_weight_loss, logged["train_base_loss"])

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


def test_training_stage_optimizer_configuration_runs_with_lightning(
    project_config: ProjectConfig,
) -> None:
    """Both stage hooks use Lightning's dict optimizer contract and train on CPU."""

    project_config.deterministic.max_epochs = 2
    project_config.diffusion.max_epochs = 2
    catalog = NetCDFCatalog(project_config)
    statistics = compute_training_statistics(catalog)
    deterministic = DeterministicLightningModule(project_config, statistics)
    diffusion = DiffusionLightningModule(
        project_config,
        statistics,
        DeterministicUNet(base_channels=4, depth=2),
        ResidualStatistics(0.0, 0.0, 1.0),
    )

    for module, learning_rate, weight_decay, max_epochs in (
        (
            deterministic,
            project_config.deterministic.learning_rate,
            project_config.deterministic.weight_decay,
            project_config.deterministic.max_epochs,
        ),
        (
            diffusion,
            project_config.diffusion.learning_rate,
            project_config.diffusion.weight_decay,
            project_config.diffusion.max_epochs,
        ),
    ):
        configured = module.configure_optimizers()
        assert set(configured) == {"optimizer", "lr_scheduler"}
        assert isinstance(configured["optimizer"], torch.optim.AdamW)
        assert configured["optimizer"].defaults["lr"] == learning_rate
        assert configured["optimizer"].defaults["weight_decay"] == weight_decay
        scheduler_config = configured["lr_scheduler"]
        assert scheduler_config["interval"] == "epoch"
        assert isinstance(scheduler_config["scheduler"], torch.optim.lr_scheduler.CosineAnnealingLR)
        assert scheduler_config["scheduler"].T_max == max_epochs

    class TinyStage(L.LightningModule):
        def __init__(self, learning_rate: float, weight_decay: float, max_epochs: int) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.0))
            self.learning_rate = learning_rate
            self.weight_decay = weight_decay
            self.max_epochs = max_epochs

        def training_step(
            self, batch: tuple[torch.Tensor, torch.Tensor], batch_index: int
        ) -> torch.Tensor:
            del batch_index
            x, target = batch
            return ((self.weight * x - target) ** 2).mean()

        def configure_optimizers(self) -> OptimizerLRSchedulerConfig:
            return cast(
                OptimizerLRSchedulerConfig,
                _optimizer_and_scheduler(
                    self, self.learning_rate, self.weight_decay, self.max_epochs
                ),
            )

    dataset = TensorDataset(torch.ones(2, 1), torch.ones(2, 1))
    for stage in (
        TinyStage(
            project_config.deterministic.learning_rate,
            project_config.deterministic.weight_decay,
            project_config.deterministic.max_epochs,
        ),
        TinyStage(
            project_config.diffusion.learning_rate,
            project_config.diffusion.weight_decay,
            project_config.diffusion.max_epochs,
        ),
    ):
        trainer = L.Trainer(
            accelerator="cpu",
            devices=1,
            max_epochs=stage.max_epochs,
            limit_train_batches=1,
            enable_checkpointing=False,
            logger=False,
            enable_model_summary=False,
        )
        trainer.fit(stage, DataLoader(dataset, batch_size=2))
        assert trainer.current_epoch == stage.max_epochs


def test_scientific_weight_decay_overrides_reach_stage_optimizers() -> None:
    config_path = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    config = load_config(
        config_path,
        environ={"UVDOWNSCALER_DATA_ROOT": "/tmp/data"},
        overrides=_parse_overrides(
            ["deterministic.weight_decay=1e-4", "diffusion.weight_decay=2e-4"]
        ),
    )
    unused_statistics = cast(TrainingStatistics, None)
    deterministic = DeterministicLightningModule(config, unused_statistics)
    diffusion = DiffusionLightningModule(
        config,
        unused_statistics,
        DeterministicUNet(base_channels=4, depth=2),
        ResidualStatistics(0.0, 0.0, 1.0),
    )

    for module, expected_weight_decay in (
        (deterministic, 1e-4),
        (diffusion, 2e-4),
    ):
        configured = module.configure_optimizers()
        assert configured["optimizer"].defaults["weight_decay"] == expected_weight_decay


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


def test_deterministic_training_requires_statistics_cache(
    project_config: ProjectConfig, monkeypatch, tmp_path
) -> None:
    project_config.data.statistics_file = str(tmp_path / "missing-statistics.json")
    monkeypatch.setattr(
        "uvdownscaler.training._make_trainer", lambda *args: pytest.fail("trainer started")
    )
    with pytest.raises(DataValidationError, match="prepare-statistics"):
        train_stage(project_config, "deterministic")


def test_validation_metrics_synchronize_across_ranks(
    project_config: ProjectConfig, monkeypatch
) -> None:
    project_config.deterministic.direction_loss_weight = 0.05
    project_config.deterministic.speed_loss_weight = 0.1
    catalog = NetCDFCatalog(project_config)
    statistics = compute_training_statistics(catalog)
    dataset = UVDownscalerDataset(catalog, "train", statistics)
    batch = torch.utils.data.default_collate([dataset[0], dataset[1]])

    deterministic = DeterministicLightningModule(project_config, statistics)
    deterministic_calls: list[tuple[str, dict[str, torch.Tensor | bool | int]]] = []

    def capture_deterministic(name: str, value: torch.Tensor, **kwargs) -> None:
        deterministic_calls.append((name, {"value": value, **kwargs}))

    monkeypatch.setattr(deterministic, "log", capture_deterministic)
    gradient_weights: list[float] = []
    original_component_loss = deterministic_models.wind_component_loss

    def capture_component_loss(
        prediction: torch.Tensor,
        target: torch.Tensor,
        validity: torch.Tensor,
        gradient_weight: float,
    ) -> torch.Tensor:
        gradient_weights.append(gradient_weight)
        return original_component_loss(prediction, target, validity, gradient_weight)

    monkeypatch.setattr(deterministic_models, "wind_component_loss", capture_component_loss)
    deterministic.on_validation_epoch_start()
    deterministic.validation_step(batch, 0)
    assert {name for name, _ in deterministic_calls} == {
        "val_loss",
        "val_base_loss",
        "val_vector_loss",
        "val_direction_loss",
        "val_speed_loss",
        "val_sea_high_wind_speed_loss",
    }
    assert all(kwargs.get("sync_dist") is True for _, kwargs in deterministic_calls)
    assert gradient_weights == [0.0, 0.0]
    logged = {name: kwargs["value"] for name, kwargs in deterministic_calls}
    assert logged["val_direction_loss"] > 0
    assert logged["val_speed_loss"] > 0
    assert logged["val_vector_loss"] > 0
    loss_value = logged["val_loss"]
    assert isinstance(loss_value, torch.Tensor)
    component_total = (
        logged["val_base_loss"]
        + logged["val_direction_loss"]
        + logged["val_speed_loss"]
        + logged["val_vector_loss"]
        + 0.5 * logged["val_sea_high_wind_speed_loss"]
    )
    assert isinstance(component_total, torch.Tensor)
    assert float(loss_value.detach()) == pytest.approx(float(component_total.detach()))
    deterministic.on_validation_epoch_end()
    assert [name for name, _ in deterministic_calls[-7:]] == [
        "val_vector_rmse",
        "val_land_vector_rmse",
        "val_sea_vector_rmse",
        "val_normalized_rmse",
        "val_sea_high_wind_vector_rmse",
        "val_sea_high_wind_speed_rmse",
        "val_sea_high_wind_cell_count",
    ]
    assert all(kwargs["sync_dist"] is False for _, kwargs in deterministic_calls[-7:])
    deterministic.on_validation_epoch_start()
    with pytest.raises(RuntimeError, match="Validation epoch produced no normalized wind elements"):
        deterministic.on_validation_epoch_end()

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


def test_validation_rmse_pools_elements_across_batches(
    project_config: ProjectConfig, monkeypatch
) -> None:
    catalog = NetCDFCatalog(project_config)
    statistics = compute_training_statistics(catalog)
    dataset = UVDownscalerDataset(catalog, "train", statistics)
    batch = torch.utils.data.default_collate([dataset[0], dataset[1]])
    project_config.deterministic.sea_high_wind_start_mps = 0.0
    project_config.deterministic.sea_high_wind_full_weight_mps = 1.0
    module = DeterministicLightningModule(project_config, statistics)

    class ZeroResidual(torch.nn.Module):
        def forward(self, inputs: torch.Tensor, time_features: torch.Tensor) -> torch.Tensor:
            del time_features
            return inputs.new_zeros((inputs.shape[0], 4, *inputs.shape[-2:]))

    monkeypatch.setattr(module, "model", ZeroResidual())
    metrics: dict[str, torch.Tensor] = {}
    monkeypatch.setattr(
        module, "log", lambda name, value, **kwargs: metrics.setdefault(name, value)
    )
    module.on_validation_epoch_start()
    module.validation_step({key: value[:1] for key, value in batch.items()}, 0)
    module.validation_step(batch, 1)
    first_error = (batch["baseline"][:1] - batch["target"][:1]).double()
    second_error = (batch["baseline"][1:] - batch["target"][1:]).double()
    expected = torch.sqrt(
        (2 * first_error.square().sum() + second_error.square().sum()) / (3 * first_error.numel())
    )
    first_physical_prediction = unnormalize_wind(batch["baseline"][:1], statistics)
    second_physical_prediction = unnormalize_wind(batch["baseline"][1:], statistics)
    first_physical_error = (first_physical_prediction - batch["raw_target"][:1]).double()
    second_physical_error = (second_physical_prediction - batch["raw_target"][1:]).double()
    first_squared_vector = first_physical_error.square().sum(dim=1)
    second_squared_vector = second_physical_error.square().sum(dim=1)
    first_land = batch["mask"][:1, 0] > 0.5
    second_land = batch["mask"][1:, 0] > 0.5
    first_sea = ~first_land
    second_sea = ~second_land
    expected_vector = {
        "all": torch.sqrt(
            (2 * first_squared_vector.sum() + second_squared_vector.sum())
            / (2 * first_squared_vector.numel() + second_squared_vector.numel())
        ),
        "land": torch.sqrt(
            (
                2 * (first_squared_vector * first_land).sum()
                + (second_squared_vector * second_land).sum()
            )
            / (2 * first_land.sum() + second_land.sum())
        ),
        "sea": torch.sqrt(
            (
                2 * (first_squared_vector * first_sea).sum()
                + (second_squared_vector * second_sea).sum()
            )
            / (2 * first_sea.sum() + second_sea.sum())
        ),
    }
    high_first = first_physical_prediction.double()
    high_second = second_physical_prediction.double()
    target_first = batch["raw_target"][:1].double()
    target_second = batch["raw_target"][1:].double()
    target_speed_first = torch.linalg.vector_norm(target_first, dim=1)
    target_speed_second = torch.linalg.vector_norm(target_second, dim=1)
    high_first_mask = (~first_land) & (
        target_speed_first >= project_config.deterministic.sea_high_wind_full_weight_mps
    )
    high_second_mask = (~second_land) & (
        target_speed_second >= project_config.deterministic.sea_high_wind_full_weight_mps
    )
    high_count = 2 * high_first_mask.sum() + high_second_mask.sum()
    high_vector_rmse = torch.sqrt(
        (
            2 * ((high_first - target_first).square().sum(dim=1) * high_first_mask).sum()
            + (((high_second - target_second).square().sum(dim=1) * high_second_mask).sum())
        )
        / high_count
    )
    high_speed_rmse = torch.sqrt(
        (
            2
            * (
                (torch.linalg.vector_norm(high_first, dim=1) - target_speed_first).square()
                * high_first_mask
            ).sum()
            + (
                (
                    (torch.linalg.vector_norm(high_second, dim=1) - target_speed_second).square()
                    * high_second_mask
                ).sum()
            )
        )
        / high_count
    )
    reduced_totals: list[torch.Tensor] = []
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(
        torch.distributed,
        "all_reduce",
        lambda totals, op: reduced_totals.append(totals.clone()),
    )
    module.on_validation_epoch_end()
    assert len(reduced_totals) == 1
    assert reduced_totals[0].shape == (11,)
    torch.testing.assert_close(metrics["val_normalized_rmse"], expected.to(module.device))
    torch.testing.assert_close(metrics["val_vector_rmse"], expected_vector["all"])
    torch.testing.assert_close(metrics["val_land_vector_rmse"], expected_vector["land"])
    torch.testing.assert_close(metrics["val_sea_vector_rmse"], expected_vector["sea"])
    torch.testing.assert_close(metrics["val_sea_high_wind_vector_rmse"], high_vector_rmse)
    torch.testing.assert_close(metrics["val_sea_high_wind_speed_rmse"], high_speed_rmse)
    torch.testing.assert_close(metrics["val_sea_high_wind_cell_count"], high_count.double())

    project_config.deterministic.sea_high_wind_full_weight_mps = 1.0e6
    metrics.clear()
    module.on_validation_epoch_start()
    module.validation_step(batch, 0)
    module.on_validation_epoch_end()
    assert torch.isnan(metrics["val_sea_high_wind_vector_rmse"])
    assert torch.isnan(metrics["val_sea_high_wind_speed_rmse"])
    assert metrics["val_sea_high_wind_cell_count"] == 0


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
