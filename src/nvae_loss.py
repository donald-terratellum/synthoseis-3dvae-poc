"""Numerically stable reconstruction and hierarchical Gaussian KL objective."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import torch
from torch import nn

from src.nvae3d import NVAEOutput


@dataclass(frozen=True)
class LossBreakdown:
    total: torch.Tensor
    mae: torch.Tensor
    lpips: torch.Tensor
    raw_kl: torch.Tensor
    kl_per_voxel: torch.Tensor
    weighted_mae: torch.Tensor
    weighted_lpips: torch.Tensor
    weighted_kl: torch.Tensor
    per_group_kl: tuple[torch.Tensor, ...]
    per_group_kl_per_voxel: tuple[torch.Tensor, ...]


def kl_warmup_factor(epoch_index: int, warmup_epochs: int) -> float:
    if epoch_index < 0:
        raise ValueError("epoch_index must be nonnegative.")
    if warmup_epochs < 0:
        raise ValueError("warmup_epochs must be nonnegative.")
    if warmup_epochs == 0:
        return 1.0
    return min(1.0, float(epoch_index + 1) / float(warmup_epochs))


def gaussian_kl_per_example(
    posterior_mean: torch.Tensor,
    posterior_logvar: torch.Tensor,
    prior_mean: torch.Tensor,
    prior_logvar: torch.Tensor,
) -> torch.Tensor:
    """Return analytic KL(q||p), summed over all non-batch dimensions in FP32."""
    q_mean = posterior_mean.float()
    q_logvar = posterior_logvar.float()
    p_mean = prior_mean.float()
    p_logvar = prior_logvar.float()
    elementwise = 0.5 * (
        p_logvar
        - q_logvar
        + torch.exp(q_logvar - p_logvar)
        + (q_mean - p_mean).square() * torch.exp(-p_logvar)
        - 1.0
    )
    return elementwise.flatten(start_dim=1).sum(dim=1)


def compute_nvae_loss(
    output: NVAEOutput,
    target: torch.Tensor,
    *,
    beta: float = 0.001,
    warmup_factor: float = 1.0,
    lpips_weight: float = 0.1,
    lpips_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
) -> LossBreakdown:
    if beta < 0.0 or lpips_weight < 0.0:
        raise ValueError("beta and lpips_weight must be nonnegative.")
    if not 0.0 <= warmup_factor <= 1.0:
        raise ValueError("warmup_factor must be in [0, 1].")
    reconstruction = output.reconstruction.float()
    target32 = target.float()
    if reconstruction.shape != target32.shape or reconstruction.ndim != 5:
        raise ValueError("reconstruction and target must have matching 5D tensor shapes.")
    mae = torch.abs(reconstruction - target32).mean(dtype=torch.float32)
    if lpips_fn is None:
        if lpips_weight > 0.0:
            raise RuntimeError("lpips_fn is required when lpips_weight is nonzero.")
        lpips_value = mae.new_zeros(())
    else:
        lpips_value = lpips_fn(output.reconstruction, target).float().mean()

    per_group_kl = tuple(
        gaussian_kl_per_example(
            group.posterior_mean,
            group.posterior_logvar,
            group.prior_mean,
            group.prior_logvar,
        ).mean()
        for group in output.groups
    )
    if not per_group_kl:
        raise ValueError("NVAE output must include at least one Gaussian latent group.")
    voxel_count = int(target32.shape[1] * target32.shape[2] * target32.shape[3] * target32.shape[4])
    raw_kl = torch.stack(per_group_kl).sum()
    kl_per_voxel = raw_kl / float(voxel_count)
    effective_beta = float(beta) * float(warmup_factor)
    weighted_mae = mae
    weighted_lpips = float(lpips_weight) * lpips_value
    weighted_kl = effective_beta * kl_per_voxel
    total = weighted_mae + weighted_lpips + weighted_kl
    return LossBreakdown(
        total=total,
        mae=mae,
        lpips=lpips_value,
        raw_kl=raw_kl,
        kl_per_voxel=kl_per_voxel,
        weighted_mae=weighted_mae,
        weighted_lpips=weighted_lpips,
        weighted_kl=weighted_kl,
        per_group_kl=per_group_kl,
        per_group_kl_per_voxel=tuple(value / float(voxel_count) for value in per_group_kl),
    )


class SliceLPIPSLoss(nn.Module):
    """Apply the existing slice-LPIPS implementation to a signed 3D batch."""

    def __init__(self, min_spatial_size: int = 64):
        super().__init__()
        try:
            from scripts.train import SliceLPIPSLoss as ExistingSliceLPIPSLoss
        except ImportError as exc:
            raise RuntimeError(
                "The existing training environment is required for LPIPS; install the project dependencies."
            ) from exc
        self.loss = ExistingSliceLPIPSLoss(min_spatial_size=min_spatial_size)

    def forward(self, reconstruction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.loss(reconstruction, target)
