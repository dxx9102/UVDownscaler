"""EDM preconditioning, noise schedule, and deterministic Heun sampling."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from uvdownscaler.models.deterministic import SharedUNetBackbone

DIFFUSION_HEAD_MODES = ("shared", "land_sea")


def edm_schedule(
    sigma_min: float,
    sigma_max: float,
    rho: float,
    steps: int,
    *,
    include_zero: bool = True,
    device: torch.device | str | None = None,
) -> Tensor:
    """Construct an EDM rho schedule from ``sigma_max`` down to ``sigma_min``."""

    if sigma_min <= 0 or sigma_max <= sigma_min or rho <= 0 or steps < 2:
        raise ValueError("Invalid EDM schedule parameters.")
    ramp = torch.linspace(0.0, 1.0, steps, device=device)
    minimum = sigma_min ** (1.0 / rho)
    maximum = sigma_max ** (1.0 / rho)
    sigmas = (maximum + ramp * (minimum - maximum)) ** rho
    if include_zero:
        sigmas = torch.cat((sigmas, torch.zeros(1, device=sigmas.device, dtype=sigmas.dtype)))
    return sigmas


class EDMPrecond(nn.Module):
    """EDM preconditioning around a two-channel conditional noise network."""

    def __init__(
        self,
        *,
        sigma_data: float,
        condition_channels: int = 10,
        base_channels: int = 32,
        depth: int = 4,
        dropout: float = 0.0,
        time_embedding_dim: int = 8,
        head_mode: str = "shared",
    ) -> None:
        super().__init__()
        if sigma_data <= 0:
            raise ValueError("sigma_data must be positive.")
        if head_mode not in DIFFUSION_HEAD_MODES:
            raise ValueError("head_mode must be 'shared' or 'land_sea'.")
        self.sigma_data = float(sigma_data)
        self.condition_channels = condition_channels
        self.base_channels = base_channels
        self.depth = depth
        self.dropout = dropout
        self.time_embedding_dim = time_embedding_dim
        self.head_mode = head_mode
        self.net = SharedUNetBackbone(
            2 + condition_channels + 1,
            2 if head_mode == "shared" else 4,
            base_channels=base_channels,
            depth=depth,
            dropout=dropout,
            time_embedding_dim=time_embedding_dim,
        )

    def forward(
        self,
        noisy: Tensor,
        sigma: Tensor,
        condition: Tensor,
        time_features: Tensor,
        region_mask: Tensor | None = None,
    ) -> Tensor:
        """Predict the denoised normalized residual for each batch item."""

        if condition.ndim != 4 or condition.shape[1] != self.condition_channels:
            raise ValueError(
                f"condition must be [B,{self.condition_channels},H,W], found {tuple(condition.shape)}."
            )
        if condition.shape[0] != noisy.shape[0]:
            raise ValueError("condition batch size must match noisy batch size.")
        sigma = sigma.reshape(-1, 1, 1, 1).to(dtype=noisy.dtype, device=noisy.device)
        c_skip = self.sigma_data**2 / (sigma**2 + self.sigma_data**2)
        c_out = sigma * self.sigma_data / torch.sqrt(sigma**2 + self.sigma_data**2)
        c_in = 1.0 / torch.sqrt(sigma**2 + self.sigma_data**2)
        c_noise = 0.25 * torch.log(sigma)
        sigma_map = c_noise.expand(-1, 1, *noisy.shape[-2:])
        network_input = torch.cat((c_in * noisy, condition, sigma_map), dim=1)
        network_output = self.net(network_input, time_features)
        if self.head_mode == "land_sea":
            if region_mask is None:
                raise ValueError("region_mask is required for land_sea diffusion heads.")
            if (
                region_mask.ndim != 4
                or region_mask.shape[1] != 1
                or region_mask.shape[0] != noisy.shape[0]
                or region_mask.shape[-2:] != noisy.shape[-2:]
            ):
                raise ValueError("region_mask must be [B,1,H,W] matching noisy residuals.")
            mask = region_mask
            is_land = mask > 0.5
            network_output = torch.where(
                is_land,
                network_output[:, 0:2],
                network_output[:, 2:4],
            )
        return c_skip * noisy + c_out * network_output


def sample_noise_sigmas(
    count: int,
    *,
    p_mean: float,
    p_std: float,
    device: torch.device | str | None = None,
) -> Tensor:
    """Sample log-normal training noise scales."""

    return torch.exp(torch.randn(count, device=device) * p_std + p_mean)


def edm_training_loss(
    denoiser: EDMPrecond,
    residual_target: Tensor,
    sigma: Tensor,
    condition: Tensor,
    time_features: Tensor,
    validity: Tensor,
    region_mask: Tensor | None = None,
) -> Tensor:
    """Masked EDM denoising loss with both wind components weighted equally."""

    sigma_view = sigma.reshape(-1, 1, 1, 1)
    noisy = residual_target + torch.randn_like(residual_target) * sigma_view
    denoised = denoiser(noisy, sigma, condition, time_features, region_mask)
    weights = (sigma_view**2 + denoiser.sigma_data**2) / (sigma_view * denoiser.sigma_data) ** 2
    expanded_validity = validity.expand_as(residual_target)
    numerator = (weights * (denoised - residual_target) ** 2 * expanded_validity).sum()
    denominator = expanded_validity.sum().clamp_min(1.0)
    return numerator / denominator


@torch.no_grad()
def sample_heun(
    denoiser: EDMPrecond,
    condition: Tensor,
    *,
    members: int,
    steps: int,
    sigma_min: float,
    sigma_max: float,
    rho: float,
    seed: int,
    time_features: Tensor,
    member_chunk_size: int | None = None,
    region_mask: Tensor | None = None,
) -> Tensor:
    """Generate reproducible members with the second-order Heun sampler.

    Returned shape is ``[members, B, 2, H, W]``. Each member starts from independent
    Gaussian noise while sharing the same deterministic condition. ``member_chunk_size``
    limits how many members execute through the denoiser at once without changing the
    sampled noise sequence.
    """

    if members < 1 or condition.shape[0] < 1:
        raise ValueError("members and batch size must be positive.")
    if member_chunk_size is not None and member_chunk_size < 1:
        raise ValueError("member_chunk_size must be positive.")
    batch = condition.shape[0]
    if time_features.shape != (batch, 4):
        raise ValueError(
            f"time_features must be [B,4] with B={batch}, found {tuple(time_features.shape)}."
        )
    sigmas = edm_schedule(
        sigma_min, sigma_max, rho, steps, include_zero=True, device=condition.device
    )
    generator = torch.Generator(device=condition.device)
    generator.manual_seed(seed)
    initial_samples = (
        torch.randn(
            (members * batch, 2, *condition.shape[-2:]),
            generator=generator,
            device=condition.device,
            dtype=condition.dtype,
        )
        * sigmas[0]
    )
    effective_chunk_size = members if member_chunk_size is None else member_chunk_size
    member_outputs: list[Tensor] = []
    for start in range(0, members, effective_chunk_size):
        chunk_members = min(effective_chunk_size, members - start)
        samples = initial_samples[start * batch : (start + chunk_members) * batch]
        repeated_condition = condition.repeat(chunk_members, 1, 1, 1)
        repeated_time_features = time_features.repeat(chunk_members, 1)
        for index in range(len(sigmas) - 1):
            sigma = sigmas[index]
            sigma_next = sigmas[index + 1]
            sigma_batch = sigma.expand(samples.shape[0])
            repeated_mask = (
                region_mask.repeat(chunk_members, 1, 1, 1) if region_mask is not None else None
            )
            denoised = denoiser(
                samples, sigma_batch, repeated_condition, repeated_time_features, repeated_mask
            )
            derivative = (samples - denoised) / sigma
            euler = samples + (sigma_next - sigma) * derivative
            if sigma_next == 0:
                samples = denoised
                continue
            next_batch = sigma_next.expand(samples.shape[0])
            denoised_next = denoiser(
                euler, next_batch, repeated_condition, repeated_time_features, repeated_mask
            )
            next_derivative = (euler - denoised_next) / sigma_next
            samples = samples + (sigma_next - sigma) * 0.5 * (derivative + next_derivative)
        member_outputs.append(samples.reshape(chunk_members, batch, *samples.shape[1:]))
    return torch.cat(member_outputs, dim=0)
