"""Stage 2: freeze the target codec and learn the deterministic SI residual."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from crdic.data import make_datasets, make_loader
from crdic.losses import VGGPerceptualLoss
from crdic.reproducibility import configure_reproducibility
from crdic.training import (
    conditional_nll,
    make_model,
    reliability_loss,
    stage2_parameters,
)


@torch.no_grad()
def evaluate(model, perceptual, loader, device, max_batches):
    model.eval()
    perceptual.eval()
    totals = {
        "bpp": 0.0, "mse": 0.0, "xb_mse": 0.0, "lpips_vgg": 0.0,
        "rho_loss": 0.0, "rho_mae": 0.0, "nll": 0.0,
    }
    count = 0
    for batch_index, batch in enumerate(loader):
        if max_batches > 0 and batch_index >= max_batches:
            break
        source = batch["source"].to(device, non_blocking=True)
        side = batch["side"].to(device, non_blocking=True)
        output = model(source, side, 0.0, compute_rho_targets=True)
        batch_size = source.shape[0]
        totals["bpp"] += float(output.rate_bpp.sum())
        totals["mse"] += float(
            F.mse_loss(output.conditional_mean, source, reduction="none")
            .flatten(1).mean(1).sum()
        )
        totals["xb_mse"] += float(
            F.mse_loss(output.target_reconstruction, source, reduction="none")
            .flatten(1).mean(1).sum()
        )
        totals["lpips_vgg"] += float(
            perceptual(source, output.conditional_mean)
        ) * batch_size
        totals["rho_loss"] += float(reliability_loss(output)) * batch_size
        totals["rho_mae"] += float(torch.stack([
            (prediction - target).abs().mean()
            for prediction, target in zip(output.rho_maps, output.rho_targets)
        ]).mean()) * batch_size
        totals["nll"] += float(conditional_nll(source, output)) * batch_size
        count += batch_size
    if count == 0:
        raise RuntimeError("validation loader produced no samples")
    result = {key: value / count for key, value in totals.items()}
    result["psnr"] = -10.0 * math.log10(max(result["mse"], 1e-10))
    result["xb_psnr"] = -10.0 * math.log10(max(result["xb_mse"], 1e-10))
    return result


def save_checkpoint(path, model, optimizer, epoch, validation,
                    source_checkpoint, config):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save({
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "validation": validation,
        "source_checkpoint": source_checkpoint,
        "stage": "crdic_stage2_deterministic_si_residual",
        "objective": {
            "lambda_mse": 1.0,
            "lambda_rho": config["stage2_lambda_rho"],
            "lambda_nll": config["stage2_lambda_nll"],
            "lambda_lpips": 0.0,
        },
    }, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--dataset",
        choices=["kitti_stereo", "cityscapes", "instereo2k"],
        default="kitti_stereo",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--min-relative-improvement", type=float, default=5e-4)
    parser.add_argument("--max-val-batches", type=int, default=40)
    parser.add_argument(
        "--resume-training",
        action="store_true",
        help="Continue Stage 2 without resetting learned SI and reliability heads.",
    )
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    configure_reproducibility(config["seed"], config["deterministic"])
    device = torch.device(args.device)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = make_model(config).to(device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint["model"], strict=True)
    if not args.resume_training:
        nn.init.zeros_(model.mean_head.weight)
        nn.init.zeros_(model.mean_head.bias)
        model.reset_reliability_heads()
    parameters = stage2_parameters(model)
    optimizer = torch.optim.Adam(parameters, lr=config["stage2_learning_rate"])
    if args.resume_training and checkpoint.get("optimizer") is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
    perceptual = VGGPerceptualLoss().to(device).eval()
    datasets = make_datasets(config, args.dataset)
    train_loader = make_loader(datasets["train"], config, "train")
    validation_loader = make_loader(datasets["val"], config, "val")

    fields = [
        "epoch", "bpp", "mse", "xb_mse", "psnr", "xb_psnr",
        "lpips_vgg", "rho_loss", "rho_mae", "nll", "selection_score", "best",
    ]
    table_path = output_dir / "validation_metrics.csv"
    with table_path.open("w", newline="", encoding="utf-8") as handle:
        csv.DictWriter(handle, fieldnames=fields).writeheader()

    best_score = math.inf
    plateau_score = math.inf
    stale = 0
    for epoch in range(args.epochs + 1):
        if epoch > 0:
            model.train()
            perceptual.eval()
            for batch in train_loader:
                source = batch["source"].to(device, non_blocking=True)
                side = batch["side"].to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                output = model(source, side, 0.0, compute_rho_targets=True)
                mse = F.mse_loss(output.conditional_mean, source)
                loss = (
                    mse
                    + config["stage2_lambda_rho"] * reliability_loss(output)
                    + config["stage2_lambda_nll"] * conditional_nll(source, output)
                )
                if not torch.isfinite(loss):
                    raise RuntimeError(f"nonfinite loss at epoch {epoch}")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                if not torch.isfinite(norm):
                    raise RuntimeError(f"nonfinite gradient at epoch {epoch}")
                optimizer.step()

        validation = evaluate(model, perceptual, validation_loader, device,
                              args.max_val_batches)
        score = validation["mse"]
        is_best = score < best_score - 1e-9
        if is_best:
            best_score = score
        meaningful = (
            plateau_score == math.inf
            or score < plateau_score * (1.0 - args.min_relative_improvement)
        )
        if meaningful:
            plateau_score = score
            stale = 0
        elif epoch > 0:
            stale += 1
        row = {
            "epoch": epoch, **validation, "selection_score": score,
            "best": "yes" if is_best else "",
        }
        with table_path.open("a", newline="", encoding="utf-8") as handle:
            csv.DictWriter(handle, fieldnames=fields).writerow(row)
        save_checkpoint(output_dir / "latest.pt", model, optimizer, epoch,
                        validation, args.checkpoint, config)
        if is_best:
            save_checkpoint(output_dir / "best.pt", model, optimizer, epoch,
                            validation, args.checkpoint, config)
        print(
            f"{epoch:04d} | bpp {validation['bpp']:.5f} | "
            f"PSNR-mu {validation['psnr']:.3f} | "
            f"PSNR-XB {validation['xb_psnr']:.3f} | "
            f"LPIPS-monitor {validation['lpips_vgg']:.4f} | "
            f"rho-MAE {validation['rho_mae']:.4f} | "
            f"NLL {validation['nll']:.4f} | "
            f"best {'yes' if is_best else 'no'} | stale {stale}", flush=True,
        )
        if epoch > 0 and stale >= args.patience:
            print(f"converged after {args.patience} stale epochs", flush=True)
            break


if __name__ == "__main__":
    main()
