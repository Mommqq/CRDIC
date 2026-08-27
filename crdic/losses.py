"""Loss functions used by the two-stage CRDIC training procedure."""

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
    """Stage-2 objective for the stochastic residual branch."""
    mse = F.mse_loss(output.reconstruction, source)
    lpips = perceptual(source, output.reconstruction)
    total = lambda_mse * mse + lambda_lpips * lpips
    return {"total": total, "mse": mse, "lpips": lpips}
