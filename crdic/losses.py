"""Loss functions used by the three-stage CRDIC training procedure."""

from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F
from lpips import LPIPS
from torch import Tensor

from .model import CRDICOutput


class VGGPerceptualLoss(nn.Module):
    """Frozen VGG-LPIPS supervision."""

    def __init__(self) -> None:
        super().__init__()
        self.metric = LPIPS(net="vgg", verbose=False)
        self.metric.requires_grad_(False)
        self.metric.eval()

    def train(self, mode: bool = True) -> "VGGPerceptualLoss":
        super().train(False)
        return self

    def forward(self, source: Tensor, reconstruction: Tensor) -> Tensor:
        source = source * 2.0 - 1.0
        reconstruction = reconstruction * 2.0 - 1.0
        return self.metric(source, reconstruction).mean()


def stochastic_objective(
    source: Tensor,
    output: CRDICOutput,
    perceptual: VGGPerceptualLoss,
    lambda_mse: float,
    lambda_lpips: float,
) -> dict[str, Tensor]:
    """Stage-3 objective for the stochastic residual branch."""
    mse = F.mse_loss(output.reconstruction, source)
    lpips = perceptual(source, output.reconstruction)
    total = lambda_mse * mse + lambda_lpips * lpips
    return {"total": total, "mse": mse, "lpips": lpips}


def residual_calibration_kl(
    source: Tensor,
    output: CRDICOutput,
    block_size: int = 8,
    epsilon: float = 1e-4,
) -> Tensor:
    """Diagnostic KL between generated and unresolved residual variance."""
    height = source.shape[-2] - source.shape[-2] % block_size
    width = source.shape[-1] - source.shape[-1] % block_size
    if height < block_size or width < block_size:
        raise ValueError("image is smaller than one complete block")

    def blocks(value: Tensor) -> Tensor:
        return F.unfold(
            value[..., :height, :width],
            kernel_size=block_size,
            stride=block_size,
        ).transpose(1, 2)

    with torch.no_grad():
        target = (
            (source - output.conditional_mean)
            / output.conditional_scale.clamp_min(1e-3)
        )
        target_variance = blocks(target).float().var(
            -1, unbiased=False
        ).clamp_min(epsilon)
    generated_variance = blocks(output.standardized_residual).float().var(
        -1, unbiased=False
    ).clamp_min(epsilon)
    value = 0.5 * (
        torch.log(generated_variance / target_variance)
        + target_variance / generated_variance
        - 1.0
    )
    return value.clamp_max(100.0).mean()
