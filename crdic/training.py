"""Shared parameter selection and calibration losses for CRDIC training."""

from __future__ import annotations

import torch
from torch import Tensor

from .model import CRDIC, CRDICOutput


STOCHASTIC_PREFIXES = (
    "stochastic_refiner.",
    "residual_upsamples.",
    "residual_head.",
)

SIDE_INFORMATION_PREFIXES = (
    "side_encoder.",
    "deep_projection.",
    "alignments.",
    "fusions.",
    "mean_upsamples.",
    "mean_head.",
    "scale_head.",
    "target_scale_head.",
)


def make_model(config: dict) -> CRDIC:
    values = config["model"]
    return CRDIC(
        codec_N=values["codec_N"],
        codec_M=values["codec_M"],
        side_channels=values["side_channels"],
        decoder_channels=values["decoder_channels"],
        max_disparities=values["max_disparities"],
        max_side_correction=values["max_side_correction"],
    )


def stage1_parameters(
    model: CRDIC,
) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    """Select the target codec and its entropy-model quantiles."""
    main_parameters: list[torch.nn.Parameter] = []
    auxiliary_parameters: list[torch.nn.Parameter] = []
    for name, parameter in model.named_parameters():
        enabled = name.startswith("codec.")
        if enabled and name.endswith(".quantiles"):
            parameter.requires_grad_(True)
            auxiliary_parameters.append(parameter)
        elif enabled:
            parameter.requires_grad_(True)
            main_parameters.append(parameter)
        else:
            parameter.requires_grad_(False)
    return main_parameters, auxiliary_parameters


def _select_prefixes(
    model: CRDIC,
    prefixes: tuple[str, ...],
) -> list[torch.nn.Parameter]:
    selected: list[torch.nn.Parameter] = []
    for name, parameter in model.named_parameters():
        enabled = name.startswith(prefixes)
        parameter.requires_grad_(enabled)
        if enabled:
            selected.append(parameter)
    return selected


def stage2_parameters(model: CRDIC) -> list[torch.nn.Parameter]:
    """Freeze Stage 1 and select the deterministic SI residual path."""
    return _select_prefixes(model, SIDE_INFORMATION_PREFIXES)


def stage3_parameters(model: CRDIC) -> list[torch.nn.Parameter]:
    """Freeze the deterministic model and select the stochastic path."""
    return _select_prefixes(model, STOCHASTIC_PREFIXES)


def reliability_loss(output: CRDICOutput) -> Tensor:
    if not output.rho_targets:
        raise ValueError("reliability targets were not computed")
    return torch.stack(
        [
            (prediction - target).square().mean()
            for prediction, target in zip(output.rho_maps, output.rho_targets)
        ]
    ).mean()


def conditional_nll(source: Tensor, output: CRDICOutput) -> Tensor:
    variance = output.conditional_scale.square().clamp_min(1e-6)
    residual = source - output.conditional_mean
    return 0.5 * (variance.log() + residual.square() / variance).mean()
