"""Shared-backbone deterministic U-Net with separate land and sea heads."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _group_count(channels: int) -> int:
    """Choose the largest GroupNorm divisor no greater than eight."""

    return max(divisor for divisor in range(1, min(8, channels) + 1) if channels % divisor == 0)


class ConvBlock(nn.Module):
    """Two 3x3 convolutions with normalization and SiLU activation."""

    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=_group_count(out_channels), num_channels=out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=_group_count(out_channels), num_channels=out_channels),
            nn.SiLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.layers = nn.Sequential(*layers)

    def forward(self, inputs: Tensor) -> Tensor:
        return self.layers(inputs)


class DownBlock(nn.Module):
    """Strided convolution followed by feature refinement."""

    def __init__(self, in_channels: int, out_channels: int, dropout: float) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(num_groups=_group_count(out_channels), num_channels=out_channels),
            nn.SiLU(inplace=True),
            ConvBlock(out_channels, out_channels, dropout),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        return self.layers(inputs)


class UpBlock(nn.Module):
    """Transposed convolution, skip concatenation, and refinement."""

    def __init__(
        self, in_channels: int, skip_channels: int, out_channels: int, dropout: float
    ) -> None:
        super().__init__()
        self.upsample = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.refine = ConvBlock(out_channels + skip_channels, out_channels, dropout)

    def forward(self, inputs: Tensor, skip: Tensor) -> Tensor:
        upsampled = self.upsample(inputs)
        if upsampled.shape[-2:] != skip.shape[-2:]:
            upsampled = F.interpolate(
                upsampled, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )
        return self.refine(torch.cat((upsampled, skip), dim=1))


class TimeFiLM(nn.Module):
    """Apply a channel-wise scale and shift predicted from a time embedding."""

    def __init__(self, embedding_dim: int, channels: int) -> None:
        super().__init__()
        self.projection = nn.Linear(embedding_dim, 2 * channels)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(self, inputs: Tensor, embedding: Tensor) -> Tensor:
        scale, shift = self.projection(embedding).chunk(2, dim=1)
        return inputs * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]


class SharedUNetBackbone(nn.Module):
    """Reflection-padded U-Net shared by deterministic heads and diffusion denoising."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        base_channels: int = 32,
        depth: int = 4,
        dropout: float = 0.0,
        time_embedding_dim: int = 8,
        pad_multiple: int | None = None,
    ) -> None:
        super().__init__()
        if base_channels < 4 or depth < 1:
            raise ValueError("base_channels must be at least 4 and depth at least 1.")
        if not isinstance(time_embedding_dim, int) or time_embedding_dim < 1:
            raise ValueError("time_embedding_dim must be positive.")
        self.pad_multiple = pad_multiple or 2**depth
        channels = [base_channels * 2 ** min(level, 3) for level in range(depth + 1)]
        self.time_mlp = nn.Sequential(
            nn.Linear(4, time_embedding_dim),
            nn.SiLU(),
            nn.Linear(time_embedding_dim, time_embedding_dim),
        )
        self.stem = ConvBlock(in_channels, channels[0], dropout)
        self.down_blocks = nn.ModuleList(
            [DownBlock(channels[index], channels[index + 1], dropout) for index in range(depth)]
        )
        self.bottleneck = ConvBlock(channels[-1], channels[-1], dropout)
        self.up_blocks = nn.ModuleList(
            [
                UpBlock(channels[index + 1], channels[index], channels[index], dropout)
                for index in reversed(range(depth))
            ]
        )
        film_channels = [channels[0], *channels[1:], channels[-1], *reversed(channels[:-1])]
        self.film_layers = nn.ModuleList(
            TimeFiLM(time_embedding_dim, channel_count) for channel_count in film_channels
        )
        self.output = nn.Conv2d(channels[0], out_channels, kernel_size=1)

    def _padding(self, height: int, width: int) -> tuple[int, int, int, int]:
        pad_height = (-height) % self.pad_multiple
        pad_width = (-width) % self.pad_multiple
        top = pad_height // 2
        bottom = pad_height - top
        left = pad_width // 2
        right = pad_width - left
        return left, right, top, bottom

    def forward(self, inputs: Tensor, time_features: Tensor) -> Tensor:
        if inputs.ndim != 4:
            raise ValueError(f"U-Net inputs must be [B,C,H,W], found {tuple(inputs.shape)}.")
        if (
            time_features.ndim != 2
            or time_features.shape != (inputs.shape[0], 4)
            or not time_features.is_floating_point()
        ):
            raise ValueError(
                "time_features must be a floating-point [B,4] tensor matching the input batch, "
                f"found {tuple(time_features.shape)}."
            )
        original_height, original_width = inputs.shape[-2:]
        left, right, top, bottom = self._padding(original_height, original_width)
        if left or right or top or bottom:
            inputs = F.pad(inputs, (left, right, top, bottom), mode="reflect")
        time_embedding = self.time_mlp(time_features)
        film_index = 0
        features = [self.film_layers[film_index](self.stem(inputs), time_embedding)]
        current = features[0]
        for block in self.down_blocks:
            film_index += 1
            current = self.film_layers[film_index](block(current), time_embedding)
            features.append(current)
        film_index += 1
        current = self.film_layers[film_index](self.bottleneck(current), time_embedding)
        for block, skip in zip(self.up_blocks, reversed(features[:-1]), strict=True):
            film_index += 1
            current = self.film_layers[film_index](block(current, skip), time_embedding)
        result = self.output(current)
        return result[..., top : top + original_height, left : left + original_width]


class DeterministicUNet(nn.Module):
    """Predict normalized land/sea residual heads, optionally with scale heads."""

    input_channels = 8
    output_channels = 4

    def __init__(
        self,
        *,
        base_channels: int = 32,
        depth: int = 4,
        dropout: float = 0.0,
        time_embedding_dim: int = 8,
        deterministic_head_mode: str = "residual",
        input_channels: int = 8,
    ) -> None:
        super().__init__()
        if deterministic_head_mode not in {"residual", "scale_residual", "sea_scale_residual"}:
            raise ValueError(
                "deterministic_head_mode must be 'residual', 'scale_residual', or "
                "'sea_scale_residual'."
            )
        if input_channels < 8:
            raise ValueError("input_channels must include six wind and two static channels.")
        self.input_channels = input_channels
        self.deterministic_head_mode = deterministic_head_mode
        self.base_channels = base_channels
        self.depth = depth
        self.dropout = dropout
        self.time_embedding_dim = time_embedding_dim
        self.backbone = SharedUNetBackbone(
            self.input_channels,
            base_channels,
            base_channels=base_channels,
            depth=depth,
            dropout=dropout,
            time_embedding_dim=time_embedding_dim,
        )
        self.land_head = nn.Conv2d(base_channels, 2, kernel_size=1)
        self.sea_head = nn.Conv2d(base_channels, 2, kernel_size=1)
        self.land_scale_head: nn.Conv2d | None = None
        self.sea_scale_head: nn.Conv2d | None = None
        if deterministic_head_mode in {"scale_residual", "sea_scale_residual"}:
            if deterministic_head_mode == "sea_scale_residual":
                self.sea_scale_head = nn.Conv2d(base_channels, 1, kernel_size=1)
                nn.init.zeros_(self.sea_scale_head.weight)
                nn.init.zeros_(cast(Tensor, self.sea_scale_head.bias))
            else:
                self.land_scale_head = nn.Conv2d(base_channels, 1, kernel_size=1)
                self.sea_scale_head = nn.Conv2d(base_channels, 1, kernel_size=1)
                land_scale_head = cast(nn.Conv2d, self.land_scale_head)
                sea_scale_head = cast(nn.Conv2d, self.sea_scale_head)
                nn.init.zeros_(land_scale_head.weight)
                nn.init.zeros_(cast(Tensor, land_scale_head.bias))
                nn.init.zeros_(sea_scale_head.weight)
                nn.init.zeros_(cast(Tensor, sea_scale_head.bias))

    def forward(self, inputs: Tensor, time_features: Tensor) -> Tensor:
        """Return residuals, and in scale mode append one scalar scale head per region."""

        shared = self.backbone(inputs, time_features)
        result = torch.cat((self.land_head(shared), self.sea_head(shared)), dim=1)
        if self.deterministic_head_mode == "scale_residual":
            assert self.land_scale_head is not None and self.sea_scale_head is not None
            result = torch.cat(
                (result, self.land_scale_head(shared), self.sea_scale_head(shared)), dim=1
            )
        elif self.deterministic_head_mode == "sea_scale_residual":
            assert self.sea_scale_head is not None
            result = torch.cat((result, self.sea_scale_head(shared)), dim=1)
        return result


def build_deterministic_input(
    wind: Tensor,
    terrain: Tensor,
    mask: Tensor,
    distance: Tensor | None = None,
    *,
    feature_set: str = "terrain-mask-v1",
) -> Tensor:
    """Flatten three wind times and append normalized static feature channels."""

    if wind.ndim != 5 or wind.shape[1:3] != (3, 2):
        raise ValueError(f"wind must be [B,3,2,H,W], found {tuple(wind.shape)}.")
    if terrain.ndim != 4 or terrain.shape[1] != 1 or mask.ndim != 4 or mask.shape[1] != 1:
        raise ValueError("terrain and mask must both be [B,1,H,W].")
    channels = [wind.flatten(1, 2), terrain, mask]
    if feature_set == "terrain-mask-coast-distance-v1":
        if distance is None:
            raise ValueError("distance is required for terrain-mask-coast-distance-v1.")
        if distance.ndim != 4 or distance.shape[1] != 1 or distance.shape[0] != wind.shape[0]:
            raise ValueError("distance must be [B,1,H,W] matching terrain and mask.")
        channels.append(distance)
    elif feature_set != "terrain-mask-v1":
        raise ValueError(f"Unknown static feature set: {feature_set!r}.")
    return torch.cat(channels, dim=1)


def compose_deterministic(
    baseline: Tensor, residual: Tensor, mask: Tensor, *, head_mode: str = "residual"
) -> Tensor:
    """Select land/sea heads and compose ``baseline * scale + residual``."""

    expected_channels = (
        4
        if head_mode == "residual"
        else 6
        if head_mode == "scale_residual"
        else 5
        if head_mode == "sea_scale_residual"
        else -1
    )
    if expected_channels < 0:
        raise ValueError("head_mode must be residual, scale_residual, or sea_scale_residual.")
    if residual.ndim != 4 or residual.shape[1] != expected_channels:
        raise ValueError(
            f"residual must have {expected_channels} channels, found {tuple(residual.shape)}."
        )
    if baseline.shape != (residual.shape[0], 2, *residual.shape[-2:]):
        raise ValueError("baseline must be [B,2,H,W] matching the residual grid.")
    if mask.shape != (residual.shape[0], 1, *residual.shape[-2:]):
        raise ValueError("mask must be [B,1,H,W] matching the residual grid.")
    land_selected = residual[:, :2]
    sea_selected = residual[:, 2:4]
    selected = torch.where(mask > 0.5, land_selected, sea_selected)
    if head_mode == "scale_residual":
        land_scale = 1.0 + residual[:, 4:5]
        sea_scale = 1.0 + residual[:, 5:6]
        scale = torch.where(mask > 0.5, land_scale, sea_scale)
        return scale * baseline + selected
    if head_mode == "sea_scale_residual":
        sea_scale = 1.0 + residual[:, 4:5]
        return torch.where(
            mask > 0.5, baseline + land_selected, sea_scale * baseline + sea_selected
        )
    return baseline + selected


def wind_component_loss(
    prediction: Tensor,
    target: Tensor,
    validity: Tensor,
    gradient_weight: float,
) -> Tensor:
    """Masked SmoothL1 plus horizontal-gradient loss for one sea/land component."""

    valid = validity.expand_as(prediction)
    valid_count = valid.sum().clamp_min(1.0)
    pointwise = F.smooth_l1_loss(prediction, target, reduction="none")
    value_loss = (pointwise * valid).sum() / valid_count
    prediction_dx = prediction[..., :, 1:] - prediction[..., :, :-1]
    target_dx = target[..., :, 1:] - target[..., :, :-1]
    valid_dx = valid[..., :, 1:] * valid[..., :, :-1]
    prediction_dy = prediction[..., 1:, :] - prediction[..., :-1, :]
    target_dy = target[..., 1:, :] - target[..., :-1, :]
    valid_dy = valid[..., 1:, :] * valid[..., :-1, :]
    gradient_numerator = ((prediction_dx - target_dx).abs() * valid_dx).sum() + (
        (prediction_dy - target_dy).abs() * valid_dy
    ).sum()
    gradient_denominator = valid_dx.sum() + valid_dy.sum()
    gradient_loss = gradient_numerator / gradient_denominator.clamp_min(1.0)
    return value_loss + gradient_weight * gradient_loss


def wind_speed_loss(prediction: Tensor, target: Tensor, validity: Tensor) -> Tensor:
    """Return masked SmoothL1 loss between physical wind-speed magnitudes."""

    prediction_speed = torch.linalg.vector_norm(prediction, dim=1, keepdim=True)
    target_speed = torch.linalg.vector_norm(target, dim=1, keepdim=True)
    valid = validity.expand_as(prediction_speed)
    pointwise = F.smooth_l1_loss(prediction_speed, target_speed, reduction="none")
    return (pointwise * valid).sum() / valid.sum().clamp_min(1.0)


def sea_high_wind_speed_loss(
    prediction: Tensor,
    target: Tensor,
    sea_validity: Tensor,
    *,
    start_mps: float,
    full_weight_mps: float,
    scale_mps: float,
) -> Tensor:
    """Return a smooth, target-speed-weighted sea high-wind radial MSE."""

    if not all(math.isfinite(value) for value in (start_mps, full_weight_mps, scale_mps)):
        raise ValueError("High-wind thresholds and scale must be finite.")
    if full_weight_mps <= start_mps or scale_mps <= 0 or start_mps < 0:
        raise ValueError("High-wind full threshold must exceed start and scale must be positive.")
    prediction_speed = torch.linalg.vector_norm(prediction, dim=1, keepdim=True)
    target_speed = torch.linalg.vector_norm(target, dim=1, keepdim=True)
    t = ((target_speed - start_mps) / (full_weight_mps - start_mps)).clamp(0.0, 1.0)
    weight = sea_validity * t.square() * (3.0 - 2.0 * t)
    squared_error = (prediction_speed - target_speed).square()
    denominator = weight.sum()
    numerator = (weight * squared_error).sum()
    normalized = numerator / (denominator * scale_mps**2).clamp_min(
        torch.finfo(numerator.dtype).tiny
    )
    return torch.where(denominator > 0, normalized, numerator * 0.0)


def wind_vector_loss(
    prediction: Tensor,
    target: Tensor,
    validity: Tensor,
    scale_mps: float,
) -> Tensor:
    """Return dimensionless masked squared-vector error for physical winds."""

    if not math.isfinite(scale_mps) or scale_mps <= 0:
        raise ValueError("Vector loss scale_mps must be finite and positive.")
    valid = validity.expand_as(prediction)
    squared_error = (prediction - target).square() * valid
    cell_count = valid[:, :1].sum().clamp_min(1.0)
    return squared_error.sum() / (cell_count * scale_mps**2)


def wind_direction_loss(
    prediction: Tensor,
    target: Tensor,
    validity: Tensor,
    *,
    min_speed_mps: float = 0.5,
) -> Tensor:
    """Return target-speed-weighted circular direction loss for physical winds."""

    prediction_speed = torch.linalg.vector_norm(prediction, dim=1, keepdim=True)
    target_speed = torch.linalg.vector_norm(target, dim=1, keepdim=True)
    valid = validity * (target_speed >= min_speed_mps).to(validity.dtype)
    nonzero_prediction = prediction_speed > torch.finfo(prediction_speed.dtype).eps
    prediction_u = torch.where(nonzero_prediction, prediction[:, 0:1], 1.0)
    prediction_v = torch.where(nonzero_prediction, prediction[:, 1:2], 0.0)
    prediction_direction = torch.atan2(prediction_v, prediction_u)
    target_direction = torch.atan2(target[:, 1:2], target[:, 0:1])
    delta = target_direction - prediction_direction
    shortest_delta = torch.atan2(torch.sin(delta), torch.cos(delta))
    weights = valid * target_speed
    denominator = weights.sum()
    numerator = (weights * (1.0 - torch.cos(shortest_delta))).sum()
    return numerator / denominator.clamp_min(torch.finfo(denominator.dtype).tiny)


@dataclass(frozen=True, slots=True)
class DeterministicLossBreakdown:
    """Equal-region deterministic loss and its globally averaged components."""

    total: Tensor
    land: Tensor
    sea: Tensor
    base: Tensor
    vector: Tensor
    direction: Tensor
    speed: Tensor
    residual_orthogonality: Tensor
    scale_identity: Tensor
    residual_orthogonality_raw: Tensor
    scale_identity_raw: Tensor
    scale_mean: Tensor
    scale_std: Tensor
    land_scale_mean: Tensor
    land_scale_std: Tensor
    sea_scale_mean: Tensor
    sea_scale_std: Tensor
    sea_high_wind_speed: Tensor


def deterministic_loss_breakdown(
    residual_prediction: Tensor,
    residual_target: Tensor,
    mask: Tensor,
    *,
    gradient_weight: float = 0.1,
    vector_loss_weight: float = 0.0,
    direction_loss_weight: float = 0.0,
    speed_loss_weight: float = 0.0,
    direction_min_speed_mps: float = 0.5,
    vector_scale_mps: float | None = None,
    physical_prediction: Tensor | None = None,
    physical_target: Tensor | None = None,
    baseline: Tensor | None = None,
    head_mode: str = "residual",
    residual_orthogonality_weight: float = 0.0,
    scale_identity_weight: float = 0.0,
    sea_high_wind_speed_loss_weight: float = 0.0,
    sea_high_wind_start_mps: float = 8.0,
    sea_high_wind_full_weight_mps: float = 12.0,
) -> DeterministicLossBreakdown:
    """Compute base and optional physical losses for land and sea regions."""

    if head_mode not in {"residual", "scale_residual", "sea_scale_residual"}:
        raise ValueError("head_mode must be residual, scale_residual, or sea_scale_residual.")
    if head_mode in {"scale_residual", "sea_scale_residual"}:
        if baseline is None:
            raise ValueError("baseline is required for scale_residual loss.")
        selected_prediction = compose_deterministic(
            baseline, residual_prediction, mask, head_mode=head_mode
        )
        total_correction = selected_prediction - baseline
        land_prediction_for_loss = total_correction
        sea_prediction_for_loss = total_correction
        residual_target_for_loss = residual_target
    else:
        land_prediction_for_loss = residual_prediction[:, :2]
        sea_prediction_for_loss = residual_prediction[:, 2:4]
        residual_target_for_loss = residual_target
    land_valid = mask[:, :1]
    sea_valid = 1.0 - land_valid
    land_base = wind_component_loss(
        land_prediction_for_loss, residual_target_for_loss, land_valid, gradient_weight
    )
    sea_base = wind_component_loss(
        sea_prediction_for_loss, residual_target_for_loss, sea_valid, gradient_weight
    )
    zero = land_base.new_zeros(())
    land_vector = zero
    sea_vector = zero
    land_direction = zero
    sea_direction = zero
    land_speed = zero
    sea_speed = zero
    sea_high_wind = zero
    if (
        vector_loss_weight > 0
        or direction_loss_weight > 0
        or speed_loss_weight > 0
        or sea_high_wind_speed_loss_weight > 0
    ):
        if physical_prediction is None or physical_target is None:
            raise ValueError("Physical prediction and target are required for physical losses.")
        if vector_loss_weight > 0:
            if vector_scale_mps is None:
                raise ValueError("Vector loss scale_mps is required when vector loss is enabled.")
            land_vector = wind_vector_loss(
                physical_prediction,
                physical_target,
                land_valid,
                vector_scale_mps,
            )
            sea_vector = wind_vector_loss(
                physical_prediction,
                physical_target,
                sea_valid,
                vector_scale_mps,
            )
        if direction_loss_weight > 0:
            land_direction = wind_direction_loss(
                physical_prediction,
                physical_target,
                land_valid,
                min_speed_mps=direction_min_speed_mps,
            )
            sea_direction = wind_direction_loss(
                physical_prediction,
                physical_target,
                sea_valid,
                min_speed_mps=direction_min_speed_mps,
            )
        if speed_loss_weight > 0:
            land_speed = wind_speed_loss(physical_prediction, physical_target, land_valid)
            sea_speed = wind_speed_loss(physical_prediction, physical_target, sea_valid)
        if sea_high_wind_speed_loss_weight > 0:
            if vector_scale_mps is None:
                raise ValueError("Vector loss scale_mps is required for high-wind loss.")
            sea_high_wind = sea_high_wind_speed_loss(
                physical_prediction,
                physical_target,
                sea_valid,
                start_mps=sea_high_wind_start_mps,
                full_weight_mps=sea_high_wind_full_weight_mps,
                scale_mps=vector_scale_mps,
            )
    base_loss = 0.5 * (land_base + sea_base)
    vector_loss = 0.5 * (land_vector + sea_vector)
    direction_loss = 0.5 * (land_direction + sea_direction)
    speed_loss = 0.5 * (land_speed + sea_speed)
    orthogonality = zero
    identity = zero
    scale_mean = zero
    scale_std = zero
    land_orth = zero
    sea_orth = zero
    land_identity = zero
    sea_identity = zero
    land_scale_mean = zero
    land_scale_std = zero
    sea_scale_mean = zero
    sea_scale_std = zero
    if head_mode in {"scale_residual", "sea_scale_residual"}:
        land_residual = residual_prediction[:, :2]
        sea_residual = residual_prediction[:, 2:4]
        if head_mode == "scale_residual":
            land_scale_delta = residual_prediction[:, 4:5]
            sea_scale_delta = residual_prediction[:, 5:6]
        else:
            land_scale_delta = torch.zeros_like(residual_prediction[:, 4:5])
            sea_scale_delta = residual_prediction[:, 4:5]
        assert baseline is not None
        denominator = baseline.square().sum(dim=1, keepdim=True).clamp_min(1.0e-6)
        land_orth = (land_residual * baseline).sum(dim=1, keepdim=True).square() / denominator
        sea_orth = (sea_residual * baseline).sum(dim=1, keepdim=True).square() / denominator

        def region_mean(value: Tensor, valid: Tensor) -> Tensor:
            return (value * valid).sum() / valid.sum().clamp_min(1.0)

        land_orth = region_mean(land_orth, land_valid)
        sea_orth = region_mean(sea_orth, sea_valid)
        land_identity = region_mean(land_scale_delta.square(), land_valid)
        sea_identity = region_mean(sea_scale_delta.square(), sea_valid)
        if head_mode == "sea_scale_residual":
            orthogonality = 0.5 * sea_orth
            identity = 0.5 * sea_identity
        else:
            orthogonality = 0.5 * (land_orth + sea_orth)
            identity = 0.5 * (land_identity + sea_identity)
        selected_scale_delta = torch.where(mask > 0.5, land_scale_delta, sea_scale_delta)
        selected_scale = 1.0 + selected_scale_delta
        scale_mean = selected_scale.mean()
        scale_std = selected_scale.std(unbiased=False)
        land_scale = 1.0 + land_scale_delta
        sea_scale = 1.0 + sea_scale_delta
        land_count = land_valid.sum().clamp_min(1.0)
        sea_count = sea_valid.sum().clamp_min(1.0)
        land_scale_mean = (land_scale * land_valid).sum() / land_count
        sea_scale_mean = (sea_scale * sea_valid).sum() / sea_count
        land_scale_std = torch.sqrt(
            ((land_scale - land_scale_mean).square() * land_valid).sum() / land_count
        )
        sea_scale_std = torch.sqrt(
            ((sea_scale - sea_scale_mean).square() * sea_valid).sum() / sea_count
        )
        scale_mean = scale_mean.detach()
        scale_std = scale_std.detach()
        land_scale_mean = land_scale_mean.detach()
        land_scale_std = land_scale_std.detach()
        sea_scale_mean = sea_scale_mean.detach()
        sea_scale_std = sea_scale_std.detach()
    land_loss = (
        land_base
        + vector_loss_weight * land_vector
        + direction_loss_weight * land_direction
        + speed_loss_weight * land_speed
        + (0.0 if head_mode == "sea_scale_residual" else residual_orthogonality_weight) * land_orth
        + (0.0 if head_mode == "sea_scale_residual" else scale_identity_weight) * land_identity
    )
    sea_loss = (
        sea_base
        + vector_loss_weight * sea_vector
        + direction_loss_weight * sea_direction
        + speed_loss_weight * sea_speed
        + residual_orthogonality_weight * sea_orth
        + scale_identity_weight * sea_identity
        + sea_high_wind_speed_loss_weight * sea_high_wind
    )
    total = (
        base_loss
        + vector_loss_weight * vector_loss
        + direction_loss_weight * direction_loss
        + speed_loss_weight * speed_loss
        + residual_orthogonality_weight * orthogonality
        + scale_identity_weight * identity
        + 0.5 * sea_high_wind_speed_loss_weight * sea_high_wind
    )
    return DeterministicLossBreakdown(
        total=total,
        land=land_loss,
        sea=sea_loss,
        base=base_loss,
        vector=vector_loss_weight * vector_loss,
        direction=direction_loss_weight * direction_loss,
        speed=speed_loss_weight * speed_loss,
        residual_orthogonality=residual_orthogonality_weight * orthogonality,
        scale_identity=scale_identity_weight * identity,
        residual_orthogonality_raw=orthogonality,
        scale_identity_raw=identity,
        scale_mean=scale_mean,
        scale_std=scale_std,
        land_scale_mean=land_scale_mean,
        land_scale_std=land_scale_std,
        sea_scale_mean=sea_scale_mean,
        sea_scale_std=sea_scale_std,
        sea_high_wind_speed=sea_high_wind_speed_loss_weight * sea_high_wind,
    )


def deterministic_loss(
    residual_prediction: Tensor,
    residual_target: Tensor,
    mask: Tensor,
    *,
    gradient_weight: float = 0.1,
    vector_loss_weight: float = 0.0,
    direction_loss_weight: float = 0.0,
    speed_loss_weight: float = 0.0,
    direction_min_speed_mps: float = 0.5,
    vector_scale_mps: float | None = None,
    physical_prediction: Tensor | None = None,
    physical_target: Tensor | None = None,
    baseline: Tensor | None = None,
    head_mode: str = "residual",
    residual_orthogonality_weight: float = 0.0,
    scale_identity_weight: float = 0.0,
    sea_high_wind_speed_loss_weight: float = 0.0,
    sea_high_wind_start_mps: float = 8.0,
    sea_high_wind_full_weight_mps: float = 12.0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return total, land, and sea losses with equal head weighting."""

    breakdown = deterministic_loss_breakdown(
        residual_prediction,
        residual_target,
        mask,
        gradient_weight=gradient_weight,
        vector_loss_weight=vector_loss_weight,
        direction_loss_weight=direction_loss_weight,
        speed_loss_weight=speed_loss_weight,
        direction_min_speed_mps=direction_min_speed_mps,
        vector_scale_mps=vector_scale_mps,
        physical_prediction=physical_prediction,
        physical_target=physical_target,
        baseline=baseline,
        head_mode=head_mode,
        residual_orthogonality_weight=residual_orthogonality_weight,
        scale_identity_weight=scale_identity_weight,
        sea_high_wind_speed_loss_weight=sea_high_wind_speed_loss_weight,
        sea_high_wind_start_mps=sea_high_wind_start_mps,
        sea_high_wind_full_weight_mps=sea_high_wind_full_weight_mps,
    )
    return breakdown.total, breakdown.land, breakdown.sea
