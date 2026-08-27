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
    """Select deterministic parameters and entropy-model quantiles."""
    main_parameters: list[torch.nn.Parameter] = []
    auxiliary_parameters: list[torch.nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if name.startswith(STOCHASTIC_PREFIXES):
            parameter.requires_grad_(False)
        elif name.endswith(".quantiles"):
            parameter.requires_grad_(True)
            auxiliary_parameters.append(parameter)
        else:
            parameter.requires_grad_(True)
            main_parameters.append(parameter)
    return main_parameters, auxiliary_parameters


def stage2_parameters(model: CRDIC) -> list[torch.nn.Parameter]:
    """Freeze the deterministic path and select the stochastic branch."""
    selected: list[torch.nn.Parameter] = []
    for name, parameter in model.named_parameters():
        enabled = name.startswith(STOCHASTIC_PREFIXES)
        parameter.requires_grad_(enabled)
        if enabled:
            selected.append(parameter)
    return selected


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
