"""Small opt-in hierarchical 3D VAE for signed seismic amplitude patches."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F


VALID_PADDING_MODES = ("reflect", "replicate", "zeros")
LOGVAR_MIN = -6.0
LOGVAR_MAX = 6.0


def _group_count(channels: int) -> int:
    groups = min(8, max(1, channels // 2))
    while channels % groups:
        groups -= 1
    return groups


def _effective_padding_mode(padding_mode: str, spatial_shape: tuple[int, int, int]) -> str:
    if padding_mode not in VALID_PADDING_MODES:
        raise ValueError(f"padding_mode must be one of {VALID_PADDING_MODES}, got {padding_mode!r}.")
    # PyTorch reflect padding requires padding < dim; fall back to replicate on 1-voxel grids.
    if padding_mode == "reflect" and min(spatial_shape) < 2:
        return "replicate"
    return padding_mode


class ResidualCell3d(nn.Module):
    def __init__(self, channels: int, padding_mode: str = "reflect"):
        super().__init__()
        groups = _group_count(channels)
        self.layers = nn.Sequential(
            nn.GroupNorm(groups, channels),
            nn.SiLU(),
            nn.Conv3d(channels, channels, kernel_size=3, padding=1, padding_mode=padding_mode),
            nn.GroupNorm(groups, channels),
            nn.SiLU(),
            nn.Conv3d(channels, channels, kernel_size=3, padding=1, padding_mode=padding_mode),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs + self.layers(inputs)


@dataclass(frozen=True)
class GaussianGroup:
    posterior_mean: torch.Tensor
    posterior_logvar: torch.Tensor
    prior_mean: torch.Tensor
    prior_logvar: torch.Tensor


@dataclass(frozen=True)
class NVAEOutput:
    reconstruction: torch.Tensor
    groups: tuple[GaussianGroup, ...]
    retrieval_feature: torch.Tensor


class _LatentScale(nn.Module):
    def __init__(
        self,
        state_channels: int,
        encoder_channels: int,
        latent_channels: int,
        groups: int,
        padding_mode: str = "reflect",
    ):
        super().__init__()
        self.latent_channels = int(latent_channels)
        self.prior_heads = nn.ModuleList(
            nn.Conv3d(
                state_channels,
                2 * latent_channels,
                kernel_size=3,
                padding=1,
                padding_mode=padding_mode,
            )
            for _ in range(groups)
        )
        self.posterior_heads = nn.ModuleList(
            nn.Conv3d(
                state_channels + encoder_channels,
                2 * latent_channels,
                kernel_size=3,
                padding=1,
                padding_mode=padding_mode,
            )
            for _ in range(groups)
        )
        # Zero-init latent heads so prior and posterior start aligned at N(0, I) (KL = 0).
        for head in (*self.prior_heads, *self.posterior_heads):
            nn.init.zeros_(head.weight)
            if head.bias is not None:
                nn.init.zeros_(head.bias)
        self.latent_projections = nn.ModuleList(
            nn.Conv3d(latent_channels, state_channels, kernel_size=1)
            for _ in range(groups)
        )
        self.state_updates = nn.ModuleList(
            ResidualCell3d(state_channels, padding_mode=padding_mode) for _ in range(groups)
        )

    @staticmethod
    def _gaussian_parameters(parameters: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, logvar = parameters.chunk(2, dim=1)
        return mean, logvar.clamp(min=LOGVAR_MIN, max=LOGVAR_MAX)

    @staticmethod
    def _draw(
        mean: torch.Tensor,
        logvar: torch.Tensor,
        generator: Optional[torch.Generator],
    ) -> torch.Tensor:
        noise = torch.randn(
            mean.shape,
            dtype=mean.dtype,
            device=mean.device,
            generator=generator,
        )
        return mean + torch.exp(0.5 * logvar) * noise

    def infer(
        self,
        state: torch.Tensor,
        encoder_features: torch.Tensor,
        stochastic: bool,
        generator: Optional[torch.Generator],
    ) -> tuple[torch.Tensor, tuple[GaussianGroup, ...]]:
        groups = []
        for prior_head, posterior_head, projection, update in zip(
            self.prior_heads,
            self.posterior_heads,
            self.latent_projections,
            self.state_updates,
        ):
            prior_mean, prior_logvar = self._gaussian_parameters(prior_head(state))
            delta_mean, delta_logvar = self._gaussian_parameters(
                posterior_head(torch.cat((state, encoder_features), dim=1))
            )
            posterior_mean = prior_mean + delta_mean
            posterior_logvar = (prior_logvar + delta_logvar).clamp(min=LOGVAR_MIN, max=LOGVAR_MAX)
            latent = (
                self._draw(posterior_mean, posterior_logvar, generator)
                if stochastic
                else posterior_mean
            )
            state = update(state + projection(latent))
            groups.append(
                GaussianGroup(
                    posterior_mean=posterior_mean,
                    posterior_logvar=posterior_logvar,
                    prior_mean=prior_mean,
                    prior_logvar=prior_logvar,
                )
            )
        return state, tuple(groups)

    def generate(
        self,
        state: torch.Tensor,
        generator: Optional[torch.Generator],
    ) -> torch.Tensor:
        for prior_head, projection, update in zip(
            self.prior_heads,
            self.latent_projections,
            self.state_updates,
        ):
            prior_mean, prior_logvar = self._gaussian_parameters(prior_head(state))
            latent = self._draw(prior_mean, prior_logvar, generator)
            state = update(state + projection(latent))
        return state


class HierarchicalNVAE3D(nn.Module):
    """NVAE-inspired hierarchy with two latent scales and no deterministic skips.

    Input and output use ``(batch, channel, x, y, z)`` tensors.  The 32x32x64
    default is downsampled exactly three times, to 4x4x8 at the coarsest scale.
    """

    def __init__(
        self,
        input_shape: tuple[int, int, int] = (32, 32, 64),
        base_width: int = 16,
        latent_channels: int = 8,
        groups_per_scale: int = 2,
        padding_mode: str = "reflect",
    ):
        super().__init__()
        self.input_shape = tuple(int(value) for value in input_shape)
        self.base_width = int(base_width)
        self.latent_channels = int(latent_channels)
        self.groups_per_scale = int(groups_per_scale)
        self.padding_mode = str(padding_mode)
        if len(self.input_shape) != 3 or any(value <= 0 or value % 8 for value in self.input_shape):
            raise ValueError("input_shape must contain three positive dimensions divisible by 8.")
        if min(self.base_width, self.latent_channels, self.groups_per_scale) <= 0:
            raise ValueError("base_width, latent_channels, and groups_per_scale must be positive.")
        if self.padding_mode not in VALID_PADDING_MODES:
            raise ValueError(
                f"padding_mode must be one of {VALID_PADDING_MODES}, got {self.padding_mode!r}."
            )

        shape_full = self.input_shape
        shape_half = tuple(value // 2 for value in self.input_shape)
        shape_mid = tuple(value // 4 for value in self.input_shape)
        shape_coarse = tuple(value // 8 for value in self.input_shape)
        pad_full = _effective_padding_mode(self.padding_mode, shape_full)
        pad_half = _effective_padding_mode(self.padding_mode, shape_half)
        pad_mid = _effective_padding_mode(self.padding_mode, shape_mid)
        pad_coarse = _effective_padding_mode(self.padding_mode, shape_coarse)

        width = self.base_width
        self.encoder_stem = nn.Sequential(
            nn.Conv3d(1, width, kernel_size=3, padding=1, padding_mode=pad_full),
            ResidualCell3d(width, padding_mode=pad_full),
        )
        self.encoder_down1 = nn.Sequential(
            nn.Conv3d(width, 2 * width, kernel_size=4, stride=2, padding=1, padding_mode=pad_full),
            ResidualCell3d(2 * width, padding_mode=pad_half),
        )
        self.encoder_down2 = nn.Sequential(
            nn.Conv3d(2 * width, 4 * width, kernel_size=4, stride=2, padding=1, padding_mode=pad_half),
            ResidualCell3d(4 * width, padding_mode=pad_mid),
        )
        self.encoder_down3 = nn.Sequential(
            nn.Conv3d(4 * width, 4 * width, kernel_size=4, stride=2, padding=1, padding_mode=pad_mid),
            ResidualCell3d(4 * width, padding_mode=pad_coarse),
        )

        self.coarse_seed = nn.Parameter(torch.zeros((1, 4 * width) + shape_coarse))
        self.coarse_latents = _LatentScale(
            4 * width,
            4 * width,
            self.latent_channels,
            self.groups_per_scale,
            padding_mode=pad_coarse,
        )
        self.coarse_to_mid = nn.Sequential(
            nn.Conv3d(4 * width, 2 * width, kernel_size=1),
            ResidualCell3d(2 * width, padding_mode=pad_mid),
        )
        self.mid_latents = _LatentScale(
            2 * width,
            4 * width,
            self.latent_channels,
            self.groups_per_scale,
            padding_mode=pad_mid,
        )
        self.decoder_up1 = nn.Sequential(
            nn.Conv3d(2 * width, width, kernel_size=3, padding=1, padding_mode=pad_half),
            ResidualCell3d(width, padding_mode=pad_half),
        )
        self.decoder_up2 = nn.Sequential(
            nn.Conv3d(width, width, kernel_size=3, padding=1, padding_mode=pad_full),
            ResidualCell3d(width, padding_mode=pad_full),
        )
        self.output_head = nn.Conv3d(width, 1, kernel_size=1)

    def _decode(self, mid_state: torch.Tensor) -> torch.Tensor:
        state = F.interpolate(mid_state, scale_factor=2, mode="trilinear", align_corners=False)
        state = self.decoder_up1(state)
        state = F.interpolate(state, scale_factor=2, mode="trilinear", align_corners=False)
        state = self.decoder_up2(state)
        return self.output_head(state)

    def forward(
        self,
        inputs: torch.Tensor,
        mode: str = "sample",
        generator: Optional[torch.Generator] = None,
    ) -> NVAEOutput:
        if mode not in {"mean", "sample"}:
            raise ValueError("mode must be 'mean' or 'sample'.")
        if inputs.ndim != 5 or inputs.shape[1] != 1 or tuple(inputs.shape[2:]) != self.input_shape:
            raise ValueError(
                f"inputs must have shape (batch, 1, {self.input_shape[0]}, "
                f"{self.input_shape[1]}, {self.input_shape[2]})."
            )

        stochastic = mode == "sample"
        features_full = self.encoder_stem(inputs)
        features_16 = self.encoder_down1(features_full)
        features_8 = self.encoder_down2(features_16)
        features_4 = self.encoder_down3(features_8)
        state = self.coarse_seed.expand(inputs.shape[0], -1, -1, -1, -1)
        state, coarse_groups = self.coarse_latents.infer(
            state, features_4, stochastic, generator
        )
        state = self.coarse_to_mid(
            F.interpolate(state, size=features_8.shape[2:], mode="trilinear", align_corners=False)
        )
        state, mid_groups = self.mid_latents.infer(state, features_8, stochastic, generator)
        groups = coarse_groups + mid_groups
        return NVAEOutput(
            reconstruction=self._decode(state),
            groups=groups,
            retrieval_feature=groups[0].posterior_mean.flatten(start_dim=1),
        )

    def decode_prior(
        self,
        batch_size: int = 1,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        state = self.coarse_seed.expand(batch_size, -1, -1, -1, -1)
        state = self.coarse_latents.generate(state, generator)
        mid_shape = tuple(value // 4 for value in self.input_shape)
        state = self.coarse_to_mid(
            F.interpolate(state, size=mid_shape, mode="trilinear", align_corners=False)
        )
        state = self.mid_latents.generate(state, generator)
        return self._decode(state)

    def architecture_summary(self) -> dict[str, object]:
        spatial = self.input_shape
        return {
            "input_shape": self.input_shape,
            "downsample_steps": 3,
            "encoder_widths": (self.base_width, 2 * self.base_width, 4 * self.base_width, 4 * self.base_width),
            "encoder_feature_shapes": (
                (self.base_width, *spatial),
                (2 * self.base_width, *(value // 2 for value in spatial)),
                (4 * self.base_width, *(value // 4 for value in spatial)),
                (4 * self.base_width, *(value // 8 for value in spatial)),
            ),
            "latent_scales": (
                tuple(value // 8 for value in self.input_shape),
                tuple(value // 4 for value in self.input_shape),
            ),
            "groups_per_scale": self.groups_per_scale,
            "latent_channels_per_group": self.latent_channels,
            "latent_group_shapes": (
                (self.latent_channels, *(value // 8 for value in spatial)),
                (self.latent_channels, *(value // 4 for value in spatial)),
            ),
            "decoder_feature_shapes": (
                (self.base_width, *(value // 2 for value in spatial)),
                (self.base_width, *spatial),
            ),
            "latent_groups": 2 * self.groups_per_scale,
            "padding_mode": self.padding_mode,
            "output_head_kernel_size": 1,
            "parameter_count": sum(parameter.numel() for parameter in self.parameters()),
        }
