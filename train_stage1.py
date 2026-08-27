"""Stage 1: train the CRDIC codec and deterministic conditional path."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from crdic.data import make_datasets, make_loader
from crdic.losses import VGGPerceptualLoss
from crdic.reproducibility import configure_reproducibility
from crdic.training import (
    conditional_nll,
    make_model,
    reliability_loss,
    stage1_parameters,
)


@torch.no_grad()
def evaluate(model, perceptual, loader, device, max_batches):
    model.eval()
    perceptual.eval()
    totals = {"bpp": 0.0, "mse": 0.0, "lpips_vgg": 0.0, "rho_mae": 0.0, "nll": 0.0}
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
            (source - output.conditional_mean).square().flatten(1).mean(1).sum()
        )
        totals["lpips_vgg"] += float(
            perceptual(source, output.conditional_mean)
        ) * batch_size
        totals["rho_mae"] += float(torch.stack([
            (prediction - target).abs().mean()
            for prediction, target in zip(output.rho_maps, output.rho_targets)
        ]).mean()) * batch_size
        totals["nll"] += float(conditional_nll(source, output)) * batch_size
        count += batch_size
    result = {name: value / count for name, value in totals.items()}
    result["psnr"] = -10.0 * math.log10(max(result["mse"], 1e-10))
    return result


def save_checkpoint(path, model, optimizer, aux_optimizer, epoch, validation,
                    target_bpp, log_rate_weight, source_checkpoint):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save({
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "aux_optimizer": aux_optimizer.state_dict() if aux_optimizer else None,
        "validation": validation,
        "target_bpp": target_bpp,
        "log_rate_weight": log_rate_weight,
        "source_checkpoint": source_checkpoint,
        "stage": "crdic_stage1_deterministic",
    }, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Optional initialization checkpoint. Omit to train from scratch.",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--dataset",
        choices=["kitti_stereo", "cityscapes", "instereo2k"],
        default="kitti_stereo",
    )
    parser.add_argument("--target-bpp", type=float, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--min-relative-improvement", type=float, default=1e-3)
    parser.add_argument("--max-val-batches", type=int, default=40)
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    configure_reproducibility(config["seed"], config["deterministic"])
    device = torch.device(args.device)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = make_model(config).to(device)
    if args.checkpoint is not None:
        source_checkpoint = torch.load(args.checkpoint, map_location="cpu")
        model.load_state_dict(source_checkpoint["model"], strict=True)
    main_parameters, auxiliary_parameters = stage1_parameters(model)
    optimizer = torch.optim.Adam(main_parameters, lr=config["base_learning_rate"])
    aux_optimizer = (
        torch.optim.Adam(auxiliary_parameters, lr=config["aux_learning_rate"])
        if auxiliary_parameters else None
    )
    perceptual = VGGPerceptualLoss().to(device).eval()
    datasets = make_datasets(config, args.dataset)
    train_loader = make_loader(datasets["train"], config, "train")
    validation_loader = make_loader(datasets["val"], config, "val")

    fields = [
        "epoch", "target_bpp", "bpp", "rate_error", "rate_weight", "psnr",
        "mse", "lpips_vgg", "rho_mae", "nll", "selection_score", "feasible", "best",
    ]
    table_path = output_dir / "validation_metrics.csv"
    with table_path.open("w", newline="", encoding="utf-8") as handle:
        csv.DictWriter(handle, fieldnames=fields).writeheader()

    log_rate_weight = math.log(config["initial_rate_weight"])
    best_score = math.inf
    best_fallback = math.inf
    plateau_score = math.inf
    stale = 0
    tolerance = max(0.003, 0.10 * args.target_bpp)
    for epoch in range(args.epochs + 1):
        rate_weight = math.exp(log_rate_weight)
        if epoch > 0:
            model.train()
            perceptual.eval()
            for batch in train_loader:
                source = batch["source"].to(device, non_blocking=True)
                side = batch["side"].to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                output = model(source, side, 0.0, compute_rho_targets=True)
                mse = F.mse_loss(output.conditional_mean, source)
                lpips = perceptual(source, output.conditional_mean)
                loss = (
                    rate_weight * output.rate_bpp.mean()
                    + config["stage1_lambda_mse"] * mse
                    + config["stage1_lambda_lpips"] * lpips
                    + config["stage1_lambda_rho"] * reliability_loss(output)
                    + config["stage1_lambda_nll"] * conditional_nll(source, output)
                )
                if not torch.isfinite(loss):
                    raise RuntimeError(f"nonfinite loss at epoch {epoch}")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(main_parameters, 1.0)
                if not torch.isfinite(norm):
                    raise RuntimeError(f"nonfinite gradient at epoch {epoch}")
                optimizer.step()
                if aux_optimizer is not None:
                    aux_optimizer.zero_grad(set_to_none=True)
                    aux_loss = model.codec.aux_loss()
                    aux_loss.backward()
                    aux_optimizer.step()

        validation = evaluate(
            model, perceptual, validation_loader, device, args.max_val_batches
        )
        rate_error = validation["bpp"] - args.target_bpp
        feasible = abs(rate_error) <= tolerance
        score = (
            config["stage1_lambda_mse"] * validation["mse"]
            + config["stage1_lambda_lpips"] * validation["lpips_vgg"]
        )
        fallback = abs(rate_error) / max(args.target_bpp, 0.01) + score
        is_best = feasible and score < best_score - 1e-6
        if best_score == math.inf and fallback < best_fallback:
            is_best = True
        if is_best:
            if feasible:
                best_score = score
            best_fallback = min(best_fallback, fallback)
        meaningful = feasible and (
            plateau_score == math.inf
            or score < plateau_score * (1.0 - args.min_relative_improvement)
        )
        if meaningful:
            plateau_score = score
            stale = 0
        elif epoch > 0 and feasible:
            stale += 1
        row = {
            "epoch": epoch, "target_bpp": args.target_bpp, **validation,
            "rate_error": rate_error, "rate_weight": rate_weight,
            "selection_score": score,
            "feasible": "yes" if feasible else "no",
            "best": "yes" if is_best else "",
        }
        with table_path.open("a", newline="", encoding="utf-8") as handle:
            csv.DictWriter(handle, fieldnames=fields).writerow(row)
        save_checkpoint(
            output_dir / "latest.pt", model, optimizer, aux_optimizer, epoch,
            validation, args.target_bpp, log_rate_weight, args.checkpoint,
        )
        if is_best:
            save_checkpoint(
                output_dir / "best.pt", model, optimizer, aux_optimizer, epoch,
                validation, args.target_bpp, log_rate_weight, args.checkpoint,
            )
        print(
            f"{epoch:03d} | bpp {validation['bpp']:.5f} | PSNR {validation['psnr']:.3f} | "
            f"LPIPS {validation['lpips_vgg']:.4f} | rho-MAE {validation['rho_mae']:.4f} | "
            f"score {score:.5f} | feasible {'yes' if feasible else 'no'} | "
            f"best {'yes' if is_best else 'no'} | "
            f"meaningful {'yes' if meaningful else 'no'} | stale {stale}",
            flush=True,
        )
        normalized_error = rate_error / max(args.target_bpp, 0.02)
        log_rate_weight = min(
            8.0, max(-8.0, log_rate_weight + config["dual_learning_rate"] * normalized_error)
        )
        if epoch > 0 and stale >= args.patience:
            print(
                f"converged after {args.patience} feasible epochs without "
                f"{100.0 * args.min_relative_improvement:.3f}% relative score improvement",
                flush=True,
            )
            break


if __name__ == "__main__":
    main()
