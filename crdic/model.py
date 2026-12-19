"""CRDIC model with reliability-gated side information and stochastic residuals."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from compressai.models import MeanScaleHyperprior
from torch import Tensor


def _groups(channels: int) -> int:
    groups = min(8, channels)
    while channels % groups:
        groups -= 1
    return groups


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(_groups(channels), channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(_groups(channels), channels),
        )
        self.activation = nn.SiLU()

    def forward(self, value: Tensor) -> Tensor:
        return self.activation(value + self.body(value))


class DownStage(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1),
            nn.GroupNorm(_groups(out_channels), out_channels),
            nn.SiLU(),
            ResidualBlock(out_channels),
        )

    def forward(self, value: Tensor) -> Tensor:
        return self.body(value)


class SideInformationEncoder(nn.Module):
    """Return full-to-deep side-information features at five scales."""

    def __init__(self, channels: list[int]) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, channels[0], 3, padding=1),
            nn.GroupNorm(_groups(channels[0]), channels[0]),
            nn.SiLU(),
            ResidualBlock(channels[0]),
        )
        self.down = nn.ModuleList(
            [
                DownStage(channels[index], channels[index + 1])
                for index in range(len(channels) - 1)
            ]
        )

    def forward(self, image: Tensor) -> list[Tensor]:
        features = [self.stem(image)]
        for stage in self.down:
            features.append(stage(features[-1]))
        return features


def _shift_horizontal(value: Tensor, displacement: int) -> tuple[Tensor, Tensor]:
    """Sample ``value[x + displacement]`` at every target position x."""
    batch, channels, height, width = value.shape
    shifted = value.new_zeros((batch, channels, height, width))
    valid = value.new_zeros((batch, 1, height, width))
    if displacement == 0:
        shifted.copy_(value)
        valid.fill_(1.0)
    elif displacement > 0 and displacement < width:
        shifted[..., : width - displacement] = value[..., displacement:]
        valid[..., : width - displacement] = 1.0
    elif displacement < 0 and -displacement < width:
        shifted[..., -displacement:] = value[..., : width + displacement]
        valid[..., -displacement:] = 1.0
    return shifted, valid


def _positive_partial_correlation(
    source_projected: Tensor,
    side_aligned: Tensor,
    target_projected: Tensor,
) -> Tensor:
    """Positive channel-wise partial correlation corr(source, side | target).

    The previous implementation subtracted the same target tensor from both
    operands.  That shared term drove the target close to one even for zero or
    shuffled side information.  The closed-form partial-correlation identity
    residualizes the two operands separately and has no shared-subtraction
    shortcut.
    """

    def correlation(first: Tensor, second: Tensor) -> Tensor:
        first = first - first.mean(dim=1, keepdim=True)
        second = second - second.mean(dim=1, keepdim=True)
        first = F.normalize(first, dim=1, eps=1e-6)
        second = F.normalize(second, dim=1, eps=1e-6)
        return (first * second).sum(dim=1, keepdim=True).clamp(-0.999, 0.999)

    rho_xy = correlation(source_projected, side_aligned)
    rho_xz = correlation(source_projected, target_projected)
    rho_yz = correlation(side_aligned, target_projected)
    denominator = torch.sqrt(
        ((1.0 - rho_xz.square()) * (1.0 - rho_yz.square())).clamp_min(1e-4)
    )
    partial = ((rho_xy - rho_xz * rho_yz) / denominator).clamp(0.0, 1.0)
    return F.avg_pool2d(partial, kernel_size=3, stride=1, padding=1)


class CorrelationAlignment(nn.Module):
    """Horizontal correlation alignment plus decoder-available reliability."""

    def __init__(self, target_channels: int, side_channels: int, max_disparity: int) -> None:
        super().__init__()
        self.max_disparity = max_disparity
        self.query = nn.Conv2d(target_channels, target_channels, 1)
        self.key = nn.Conv2d(side_channels, target_channels, 1)
        self.value = nn.Conv2d(side_channels, target_channels, 1)
        self.rho_head = nn.Sequential(
            nn.Conv2d(target_channels * 3 + 3, target_channels, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(target_channels, 1, 1),
            nn.Sigmoid(),
        )
        # Fusion confidence and theoretical effective correlation are
        # different quantities.  The former controls deterministic feature
        # injection; the latter estimates conditional variance reduction.
        self.effective_rho_head = nn.Sequential(
            nn.Conv2d(target_channels * 3 + 3, target_channels, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(target_channels, 1, 1),
            nn.Sigmoid(),
        )
        # A strictly zero last layer blocks gradients into the reliability
        # feature extractor and under AMP the tiny input-dependent gradients
        # can underflow.  A small initialization keeps the same prior while
        # allowing rho to become input dependent from the first update.
        nn.init.normal_(self.rho_head[2].weight, mean=0.0, std=1e-3)
        nn.init.constant_(self.rho_head[2].bias, -2.0)
        nn.init.normal_(self.effective_rho_head[2].weight, mean=0.0, std=1e-3)
        nn.init.constant_(self.effective_rho_head[2].bias, -2.0)

    @property
    def displacements(self) -> range:
        return range(-self.max_disparity, self.max_disparity + 1)

    def forward(
        self,
        target: Tensor,
        side: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if side.shape[-2:] != target.shape[-2:]:
            side = F.interpolate(side, size=target.shape[-2:], mode="bilinear", align_corners=False)
        query = self.query(target)
        # A zero side-information tensor must represent zero innovation.  Bias
        # terms here otherwise turn missing side information into a learned
        # constant feature and create spuriously high correlation targets.
        key = F.conv2d(side, self.key.weight, bias=None)
        value = F.conv2d(side, self.value.weight, bias=None)
        normalized_query = F.normalize(query, dim=1, eps=1e-6)
        normalized_key = F.normalize(key, dim=1, eps=1e-6)
        scores = []
        validities = []
        for displacement in self.displacements:
            shifted_key, valid = _shift_horizontal(normalized_key, displacement)
            score = (normalized_query * shifted_key).sum(dim=1, keepdim=True)
            scores.append(score)
            validities.append(valid)
        score_volume = torch.cat(scores, dim=1)
        validity = torch.cat(validities, dim=1)
        score_volume = score_volume.masked_fill(validity == 0, -1e4)
        weights = torch.softmax(score_volume * 8.0, dim=1)
        aligned = torch.zeros_like(query)
        for index, displacement in enumerate(self.displacements):
            shifted_value, _ = _shift_horizontal(value, displacement)
            aligned = aligned + weights[:, index : index + 1] * shifted_value
        entropy = -(weights.clamp_min(1e-8) * weights.clamp_min(1e-8).log()).sum(
            dim=1,
            keepdim=True,
        )
        maximum_entropy = math.log(max(weights.shape[1], 2))
        confidence = (1.0 - entropy / maximum_entropy).clamp(0.0, 1.0)
        peak_values = score_volume.topk(k=2, dim=1).values
        peak_score = peak_values[:, :1].clamp(-1.0, 1.0)
        peak_margin = (peak_values[:, :1] - peak_values[:, 1:2]).clamp(0.0, 2.0)
        reliability_features = torch.cat(
            (
                query,
                aligned,
                (query - aligned).abs(),
                confidence,
                peak_score,
                peak_margin,
            ),
            dim=1,
        )
        fusion_gate = self.rho_head(reliability_features)
        rho = self.effective_rho_head(reliability_features)
        # Missing side information is an exact, observable condition at the
        # decoder.  Enforce rho=0 structurally instead of asking a sigmoid head
        # to approximate zero from finite training examples.
        side_available = (side.abs().mean(dim=1, keepdim=True) > 1e-6).to(rho.dtype)
        fusion_gate = fusion_gate * side_available
        rho = rho * side_available
        return aligned, fusion_gate, rho, query

    def project_source(self, source_feature: Tensor, target_size: tuple[int, int]) -> Tensor:
        if source_feature.shape[-2:] != target_size:
            source_feature = F.interpolate(
                source_feature,
                size=target_size,
                mode="bilinear",
                align_corners=False,
            )
        return F.conv2d(source_feature, self.value.weight, bias=None)


class ReliabilityFusion(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.innovation = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1),
            nn.GroupNorm(_groups(channels), channels),
            nn.SiLU(),
            ResidualBlock(channels),
        )

    def forward(self, target: Tensor, aligned_side: Tensor, rho: Tensor) -> Tensor:
        conditioned = self.innovation(torch.cat((target, aligned_side), dim=1))
        baseline = self.innovation(
            torch.cat((target, torch.zeros_like(aligned_side)), dim=1)
        )
        update = conditioned - baseline
        return target + 0.25 * rho * torch.tanh(update)


class MeanUpsample(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(_groups(out_channels), out_channels),
            nn.SiLU(),
            ResidualBlock(out_channels),
        )

    def forward(self, value: Tensor, size: tuple[int, int]) -> Tensor:
        value = F.interpolate(value, size=size, mode="bilinear", align_corners=False)
        return self.body(value)


class ResidualUpsample(nn.Module):
    """Conditionally upsample a zero-mean residual without adding even bias."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.value = nn.Conv2d(
            in_channels, out_channels, 3, padding=1, bias=False
        )
        self.modulation = nn.Conv2d(out_channels + 1, out_channels * 2, 3, padding=1)

    def forward(
        self,
        residual: Tensor,
        aligned_side: Tensor,
        rho: Tensor,
        size: tuple[int, int],
    ) -> Tensor:
        residual = F.interpolate(residual, size=size, mode="bilinear", align_corners=False)
        residual = self.value(residual)
        gamma, _ = self.modulation(torch.cat((aligned_side, rho), dim=1)).chunk(2, dim=1)
        residual = residual * (1.0 + 0.1 * rho * torch.tanh(gamma))
        # Do not force every feature channel to unit variance.  In v3 this
        # normalization was repeated at every scale and amplified weak chroma
        # components into visible colour fringes.
        return residual


class NoiseShapingUNet(nn.Module):
    """Antithetic one-pass noise shaper at 1/8 resolution.

    Beta is deliberately absent from this module.  It scales the final
    stochastic residual and must not change the learned residual distribution.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        input_channels = channels * 3 + 1
        hidden = channels
        middle = channels + channels // 2
        self.input = nn.Sequential(
            nn.Conv2d(input_channels, hidden, 3, padding=1),
            nn.GroupNorm(_groups(hidden), hidden),
            nn.SiLU(),
            ResidualBlock(hidden),
        )
        self.down = DownStage(hidden, middle)
        self.middle = nn.Sequential(ResidualBlock(middle), ResidualBlock(middle))
        self.up = MeanUpsample(middle, hidden)
        self.output = nn.Sequential(
            nn.Conv2d(hidden * 2, hidden, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden, channels, 3, padding=1),
        )
        self.noise_scale = nn.Sequential(
            nn.Conv2d(channels * 2 + 1, channels, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 1),
            nn.Softplus(),
        )
        scale_head = self.noise_scale[2]
        nn.init.zeros_(scale_head.weight)
        nn.init.constant_(scale_head.bias, -2.5)

    def _shape_once(
        self,
        center: Tensor,
        aligned_side: Tensor,
        rho: Tensor,
        scaled_noise: Tensor,
    ) -> Tensor:
        noisy = center + scaled_noise
        inputs = torch.cat(
            (noisy, center, aligned_side, rho),
            dim=1,
        )
        shallow = self.input(inputs)
        deep = self.middle(self.down(shallow))
        deep = self.up(deep, shallow.shape[-2:])
        removed = self.output(torch.cat((shallow, deep), dim=1))
        return noisy - removed - center

    def forward(
        self,
        center: Tensor,
        aligned_side: Tensor,
        rho: Tensor,
        noise: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        if noise is None:
            noise = torch.randn_like(center)
        if noise.shape != center.shape:
            raise ValueError("noise shape must match the stochastic feature")
        scale = self.noise_scale(torch.cat((center, aligned_side, rho), dim=1))
        scaled_noise = scale * noise
        positive = self._shape_once(center, aligned_side, rho, scaled_noise)
        negative = self._shape_once(center, aligned_side, rho, -scaled_noise)
        # r(epsilon) = -r(-epsilon) by construction.  This prevents the
        # stochastic path from becoming a deterministic error-correction head.
        retained = 0.5 * (positive - negative)
        return retained, scale


class TargetHyperpriorCodec(nn.Module):
    """Expose the quantized target latent and differentiable rate."""

    def __init__(self, N: int, M: int) -> None:
        super().__init__()
        self.model = MeanScaleHyperprior(N=N, M=M)

    def forward(
        self,
        source: Tensor,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor], Tensor]:
        y = self.model.g_a(source)
        z = self.model.h_a(y)
        z_hat, z_likelihoods = self.model.entropy_bottleneck(z)
        gaussian_parameters = self.model.h_s(z_hat)
        scales_hat, means_hat = gaussian_parameters.chunk(2, dim=1)
        y_hat, y_likelihoods = self.model.gaussian_conditional(
            y,
            scales_hat,
            means=means_hat,
        )
        pixels = source.shape[-2] * source.shape[-1]
        bits = torch.zeros(source.shape[0], device=source.device)
        for likelihood in (y_likelihoods, z_likelihoods):
            bits = bits + (-torch.log2(likelihood.clamp_min(1e-9))).flatten(1).sum(1)
        target_reconstruction = self.model.g_s(y_hat)
        return (
            y_hat,
            target_reconstruction,
            {"y": y_likelihoods, "z": z_likelihoods},
            bits / pixels,
        )

    def aux_loss(self) -> Tensor:
        return self.model.aux_loss()

    def update(self, force: bool = False) -> bool:
        return self.model.update(force=force)


@dataclass(frozen=True)
class CRDICOutput:
    reconstruction: Tensor
    conditional_mean: Tensor
    conditional_scale: Tensor
    standardized_residual: Tensor
    theoretical_beta: Tensor
    residual_strength: Tensor
    rate_bpp: Tensor
    likelihoods: dict[str, Tensor]
    rho_maps: tuple[Tensor, ...]
    fusion_maps: tuple[Tensor, ...]
    rho_targets: tuple[Tensor, ...]
    stochastic_feature_scale: Tensor
    target_latent: Tensor
    target_reconstruction: Tensor


class CRDIC(nn.Module):
    """Conditional Residual Decomposition for distributed image compression."""

    def __init__(
        self,
        codec_N: int = 96,
        codec_M: int = 128,
        side_channels: list[int] | None = None,
        decoder_channels: list[int] | None = None,
        max_disparities: list[int] | None = None,
        max_side_correction: float = 0.25,
    ) -> None:
        super().__init__()
        side_channels = side_channels or [48, 64, 96, 128, 128]
        decoder_channels = decoder_channels or [48, 64, 96, 128, 128]
        max_disparities = max_disparities or [16, 12, 8, 4, 2]
        if not (len(side_channels) == len(decoder_channels) == len(max_disparities) == 5):
            raise ValueError("the final model requires exactly five spatial scales")
        self.codec = TargetHyperpriorCodec(codec_N, codec_M)
        self.max_side_correction = float(max_side_correction)
        self.side_encoder = SideInformationEncoder(side_channels)
        self.deep_projection = nn.Conv2d(codec_M, decoder_channels[4], 1)
        self.alignments = nn.ModuleList(
            [
                CorrelationAlignment(
                    decoder_channels[level],
                    side_channels[level],
                    max_disparities[level],
                )
                for level in range(5)
            ]
        )
        self.fusions = nn.ModuleList(
            [ReliabilityFusion(channels) for channels in decoder_channels]
        )
        self.mean_upsamples = nn.ModuleDict(
            {
                "4_3": MeanUpsample(decoder_channels[4], decoder_channels[3]),
                "3_2": MeanUpsample(decoder_channels[3], decoder_channels[2]),
                "2_1": MeanUpsample(decoder_channels[2], decoder_channels[1]),
                "1_0": MeanUpsample(decoder_channels[1], decoder_channels[0]),
            }
        )
        self.stochastic_refiner = NoiseShapingUNet(decoder_channels[3])
        self.residual_upsamples = nn.ModuleDict(
            {
                "3_2": ResidualUpsample(decoder_channels[3], decoder_channels[2]),
                "2_1": ResidualUpsample(decoder_channels[2], decoder_channels[1]),
                "1_0": ResidualUpsample(decoder_channels[1], decoder_channels[0]),
            }
        )
        self.mean_head = nn.Conv2d(decoder_channels[0], 3, 3, padding=1)
        self.scale_head = nn.Conv2d(decoder_channels[0], 3, 3, padding=1)
        self.target_scale_head = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 1, 3, padding=1),
            nn.Softplus(),
        )
        self.residual_head = nn.Conv2d(
            decoder_channels[0], 3, 3, padding=1, bias=False
        )
        nn.init.zeros_(self.scale_head.weight)
        nn.init.constant_(self.scale_head.bias, -3.0)
        nn.init.zeros_(self.target_scale_head[2].weight)
        nn.init.constant_(self.target_scale_head[2].bias, -2.75)

    def reset_reliability_heads(self) -> None:
        """Initialize rho predictors when reliability training begins."""
        for alignment in self.alignments:
            first = alignment.rho_head[0]
            last = alignment.rho_head[2]
            first.reset_parameters()
            nn.init.normal_(last.weight, mean=0.0, std=1e-3)
            nn.init.constant_(last.bias, -2.0)
            effective_first = alignment.effective_rho_head[0]
            effective_last = alignment.effective_rho_head[2]
            effective_first.reset_parameters()
            nn.init.normal_(effective_last.weight, mean=0.0, std=1e-3)
            nn.init.constant_(effective_last.bias, -2.0)

    def conditional_modules(self) -> tuple[nn.Module, ...]:
        return (
            self.side_encoder,
            self.alignments,
            self.fusions,
            self.stochastic_refiner,
            self.residual_upsamples,
            self.scale_head,
            self.target_scale_head,
            self.residual_head,
        )

    def reset_conditional_modules(self) -> None:
        """Reset modules that are intentionally inactive during warmup."""
        for module in self.conditional_modules():
            for child in module.modules():
                if child is not module and hasattr(child, "reset_parameters"):
                    child.reset_parameters()
            if hasattr(module, "reset_parameters"):
                module.reset_parameters()
        self.reset_reliability_heads()
        nn.init.zeros_(self.scale_head.weight)
        nn.init.constant_(self.scale_head.bias, -3.0)
        nn.init.zeros_(self.target_scale_head[2].weight)
        nn.init.constant_(self.target_scale_head[2].bias, -2.75)

    @staticmethod
    def _strength(reference: Tensor, strength: Tensor | float) -> Tensor:
        value = torch.as_tensor(strength, device=reference.device, dtype=reference.dtype)
        value = value.clamp(0.0, 1.0)
        if value.ndim == 0:
            value = value.expand(reference.shape[0])
        if value.ndim != 1 or value.shape[0] != reference.shape[0]:
            raise ValueError("strength must be scalar or one value per image")
        return value

    @staticmethod
    def theory_control(rho: Tensor, tradeoff: Tensor) -> tuple[Tensor, Tensor]:
        """Map the external D-P control to the manuscript's beta.

        The deterministic conditional mean already has the distortion-optimal
        variance ratio beta=rho.  The external control therefore traverses
        beta from rho to one; it is not beta itself.  The returned residual
        multiplier gives the requested total variance under the local
        conditional-Gaussian decomposition.
        """
        target_beta = rho + tradeoff * (1.0 - rho)
        # Algebraically cancel (1-rho) before division:
        #   (beta^2-rho^2)/(1-rho^2)
        # = tau [2 rho + tau (1-rho)]/(1+rho).
        # The former expression is 0/0 at rho=1 and its unselected sqrt
        # branch produced NaN gradients through torch.where.  This expression
        # has the exact continuous limit strength=sqrt(tau) at rho=1.
        strength_squared = tradeoff * (
            2.0 * rho + tradeoff * (1.0 - rho)
        ) / (1.0 + rho).clamp_min(1e-6)
        safe_strength = torch.sqrt(strength_squared.clamp_min(1e-12))
        residual_strength = torch.where(
            tradeoff <= 0.0,
            torch.zeros_like(safe_strength),
            safe_strength,
        )
        return target_beta, residual_strength

    def _align_and_fuse(
        self,
        level: int,
        target: Tensor,
        side_feature: Tensor,
        source_feature: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
        aligned, fusion_gate, rho, _ = self.alignments[level](target, side_feature)
        fused = self.fusions[level](target, aligned, fusion_gate)
        return fused, aligned, fusion_gate, rho

    @staticmethod
    def _operational_rho_targets(
        source: Tensor,
        target_reconstruction: Tensor,
        conditional_mean: Tensor,
        rho_maps: list[Tensor],
    ) -> tuple[Tensor, ...]:
        """Measure usable side-information correlation by distortion reduction.

        The source is used only to construct a training target.  At inference
        rho is predicted exclusively from decoder-available target and side
        features.  Negative side-information utility is clipped to zero.
        """
        with torch.no_grad():
            target_error = (source - target_reconstruction).square().mean(1, keepdim=True)
            conditional_error = (source - conditional_mean).square().mean(1, keepdim=True)
            target_error = F.avg_pool2d(target_error, 7, stride=1, padding=3)
            conditional_error = F.avg_pool2d(
                conditional_error, 7, stride=1, padding=3
            )
            explained_fraction = (
                (target_error - conditional_error) / target_error.clamp_min(1e-6)
            ).clamp(0.0, 1.0)
            rho_full = explained_fraction.sqrt()
            return tuple(
                F.interpolate(
                    rho_full,
                    size=rho.shape[-2:],
                    mode="area" if rho.shape[-2:] != rho_full.shape[-2:] else "nearest",
                )
                for rho in rho_maps
            )

    def forward(
        self,
        source: Tensor,
        side: Tensor,
        strength: Tensor | float,
        noise: Tensor | None = None,
        compute_rho_targets: bool = True,
    ) -> CRDICOutput:
        strength_tensor = self._strength(source, strength)
        target_latent, target_reconstruction, likelihoods, rate_bpp = self.codec(source)
        # Remove the encoder's zero-input response at every scale.  This keeps
        # side information as an innovation signal and prevents its biases from
        # becoming a second unconditional decoder.
        zero_features = self.side_encoder(torch.zeros_like(side))
        side_features = [
            feature - baseline
            for feature, baseline in zip(self.side_encoder(side), zero_features)
        ]
        # rho supervision is computed from the operational reduction in
        # conditional error after reconstruction, not from feature similarity.
        source_features: list[Tensor | None] = [None] * 5

        rho_maps: list[Tensor] = []
        fusion_maps: list[Tensor] = []
        rho_targets: list[Tensor] = []

        mean4 = self.deep_projection(target_latent)
        mean4, aligned4, gate4, rho4 = self._align_and_fuse(
            4, mean4, side_features[4], source_features[4]
        )
        fusion_maps.append(gate4)
        rho_maps.append(rho4)

        mean3 = self.mean_upsamples["4_3"](mean4, side_features[3].shape[-2:])
        mean3, aligned3, gate3, rho3 = self._align_and_fuse(
            3, mean3, side_features[3], source_features[3]
        )
        fusion_maps.append(gate3)
        rho_maps.append(rho3)

        residual3, feature_scale = self.stochastic_refiner(
            mean3,
            aligned3,
            rho3,
            noise,
        )

        mean2 = self.mean_upsamples["3_2"](mean3, side_features[2].shape[-2:])
        mean2, aligned2, gate2, rho2 = self._align_and_fuse(
            2, mean2, side_features[2], source_features[2]
        )
        residual2 = self.residual_upsamples["3_2"](
            residual3, aligned2, rho2, mean2.shape[-2:]
        )
        fusion_maps.append(gate2)
        rho_maps.append(rho2)

        mean1 = self.mean_upsamples["2_1"](mean2, side_features[1].shape[-2:])
        mean1, aligned1, gate1, rho1 = self._align_and_fuse(
            1, mean1, side_features[1], source_features[1]
        )
        residual1 = self.residual_upsamples["2_1"](
            residual2, aligned1, rho1, mean1.shape[-2:]
        )
        fusion_maps.append(gate1)
        rho_maps.append(rho1)

        mean0 = self.mean_upsamples["1_0"](mean1, side_features[0].shape[-2:])
        mean0, aligned0, gate0, rho0 = self._align_and_fuse(
            0, mean0, side_features[0], source_features[0]
        )
        residual0 = self.residual_upsamples["1_0"](
            residual1, aligned0, rho0, mean0.shape[-2:]
        )
        fusion_maps.append(gate0)
        rho_maps.append(rho0)

        mean_correction = self.max_side_correction * torch.tanh(self.mean_head(mean0))
        # rho=0 is an exact target-only fallback, not merely a learned trend.
        conditional_mean = (
            target_reconstruction + gate0 * mean_correction
        ).clamp(0.0, 1.0)
        # Base uncertainty is predicted only from the target bitstream
        # reconstruction.  Side information affects it exclusively through
        # the explicit effective-rho reduction below.
        base_scale_luma = self.target_scale_head(target_reconstruction) + 1e-4
        base_scale = base_scale_luma.expand(-1, 3, -1, -1)
        # Local Gaussian theory: side information reduces the residual
        # conditional standard deviation by sqrt(1-rho^2).
        uncertainty_reduction = torch.sqrt((1.0 - rho0.square()).clamp_min(1e-4))
        conditional_scale = base_scale * uncertainty_reduction
        raw_residual = self.residual_head(residual0)
        # Stochasticity represents unresolved texture, not a second mean
        # decoder.  Remove low-frequency structure before applying beta.
        raw_residual = raw_residual - F.avg_pool2d(
            raw_residual, kernel_size=9, stride=1, padding=4
        )
        # A single sample-wise normalization fixes only the global stochastic
        # scale.  It preserves learned RGB covariance and relative chroma
        # energy, unlike the per-channel GroupNorm used by v3.
        raw_residual = raw_residual - raw_residual.mean(
            dim=(1, 2, 3), keepdim=True
        )
        residual_rms = raw_residual.square().mean(
            dim=(1, 2, 3), keepdim=True
        ).add(1e-6).sqrt()
        standardized_residual = raw_residual / residual_rms
        tradeoff_map = strength_tensor[:, None, None, None]
        theoretical_beta, residual_strength = self.theory_control(
            rho0, tradeoff_map
        )
        reconstruction = (
            conditional_mean
            + residual_strength * conditional_scale * standardized_residual
        ).clamp(0.0, 1.0)
        if compute_rho_targets:
            rho_targets = list(
                self._operational_rho_targets(
                    source,
                    target_reconstruction,
                    conditional_mean,
                    rho_maps,
                )
            )
        return CRDICOutput(
            reconstruction=reconstruction,
            conditional_mean=conditional_mean,
            conditional_scale=conditional_scale,
            standardized_residual=standardized_residual,
            theoretical_beta=theoretical_beta,
            residual_strength=residual_strength,
            rate_bpp=rate_bpp,
            likelihoods=likelihoods,
            rho_maps=tuple(rho_maps),
            fusion_maps=tuple(fusion_maps),
            rho_targets=tuple(rho_targets),
            stochastic_feature_scale=feature_scale,
            target_latent=target_latent,
            target_reconstruction=target_reconstruction.clamp(0.0, 1.0),
        )
