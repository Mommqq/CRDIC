"""Stage 2: train the CRDIC stochastic residual branch at a fixed bitrate."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from crdic.data import make_datasets, make_loader
from crdic.losses import VGGPerceptualLoss, stochastic_objective
from crdic.model import CRDIC
from crdic.reproducibility import configure_reproducibility
from crdic.training import make_model, stage2_parameters


def psnr(mse: float) -> float:
    return -10.0 * math.log10(max(mse, 1e-10))


@torch.no_grad()
def evaluate(
    model: CRDIC,
    perceptual: VGGPerceptualLoss,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    taus: list[float],
    seed: int,
    max_batches: int,
) -> list[dict[str, float]]:
    model.eval()
    rows = []
    for tau_index, tau in enumerate(taus):
        totals = {name: 0.0 for name in (
            "bpp", "mse", "lpips_vgg", "rho",
            "beta_target", "stochastic_rms", "pair_lpips_vgg",
        )}
        count = 0
        first_generator = torch.Generator(device=device).manual_seed(seed + 2 * tau_index)
        second_generator = torch.Generator(device=device).manual_seed(seed + 2 * tau_index + 1)
        for batch_index, batch in enumerate(loader):
            if max_batches > 0 and batch_index >= max_batches:
                break
            source = batch["source"].to(device, non_blocking=True)
            side = batch["side"].to(device, non_blocking=True)
            shape = (source.shape[0], 128, source.shape[-2] // 8, source.shape[-1] // 8)
            noise1 = torch.randn(shape, generator=first_generator, device=device)
            noise2 = torch.randn(shape, generator=second_generator, device=device)
            output1 = model(source, side, tau, noise=noise1, compute_rho_targets=False)
            output2 = model(source, side, tau, noise=noise2, compute_rho_targets=False)
            batch_size = source.shape[0]
            totals["bpp"] += float(output1.rate_bpp.sum())
            totals["mse"] += float(
                F.mse_loss(output1.reconstruction, source, reduction="none")
                .flatten(1).mean(1).sum()
            )
            totals["lpips_vgg"] += float(perceptual(source, output1.reconstruction)) * batch_size
            totals["rho"] += float(output1.rho_maps[-1].mean()) * batch_size
            totals["beta_target"] += float(output1.theoretical_beta.mean()) * batch_size
            totals["stochastic_rms"] += float(
                (output1.reconstruction - output1.conditional_mean).square().mean().sqrt()
            ) * batch_size
            totals["pair_lpips_vgg"] += float(
                perceptual(output1.reconstruction, output2.reconstruction)
            ) * batch_size
            count += batch_size
        row = {name: value / count for name, value in totals.items()}
        row["tau"] = tau
        row["psnr"] = psnr(row.pop("mse"))
        rows.append(row)
    return rows


def save_checkpoint(
    path: Path,
    model: CRDIC,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    rows: list[dict[str, float]],
    source_checkpoint: str,
) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save({
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "validation": rows,
        "source_checkpoint": source_checkpoint,
        "stage": "crdic_stage2_stochastic",
    }, temporary)
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dataset", choices=["kitti_stereo", "cityscapes", "instereo2k"], default="kitti_stereo")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--min-relative-improvement", type=float, default=1e-3)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-val-batches", type=int, default=40)
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    configure_reproducibility(config["seed"], config["deterministic"])
    device = torch.device(args.device)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = make_model(config).to(device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint["model"], strict=True)
    parameters = stage2_parameters(model)
    optimizer = torch.optim.Adam(parameters, lr=config["learning_rate"])
    perceptual = VGGPerceptualLoss().to(device).eval()
    datasets = make_datasets(config, args.dataset)
    train_loader = make_loader(datasets["train"], config, "train")
    validation_loader = make_loader(datasets["val"], config, "val")

    fields = [
        "epoch", "tau", "bpp", "psnr", "lpips_vgg",
        "rho", "beta_target", "stochastic_rms",
        "pair_lpips_vgg", "best",
    ]
    table_path = output_dir / "validation_metrics.csv"
    with table_path.open("w", newline="", encoding="utf-8") as handle:
        csv.DictWriter(handle, fieldnames=fields).writeheader()

    validation_taus = [float(value) for value in config["validation_taus"]]
    selection_tau = 0.05
    best_score = math.inf
    plateau_score = math.inf
    stale = 0
    for epoch in range(args.epochs + 1):
        if epoch > 0:
            model.train()
            perceptual.eval()
            for batch_index, batch in enumerate(train_loader):
                if args.max_train_batches > 0 and batch_index >= args.max_train_batches:
                    break
                source = batch["source"].to(device, non_blocking=True)
                side = batch["side"].to(device, non_blocking=True)
                tau = torch.empty((), device=device).uniform_(
                    config["tau_min"], config["tau_max"]
                )
                optimizer.zero_grad(set_to_none=True)
                sampled = model(source, side, tau, compute_rho_targets=False)
                losses = stochastic_objective(
                    source,
                    sampled,
                    perceptual,
                    config["stage2_lambda_mse"],
                    config["stage2_lambda_lpips"],
                )
                if not torch.isfinite(losses["total"]):
                    raise RuntimeError(f"nonfinite loss at epoch {epoch}, batch {batch_index}")
                losses["total"].backward()
                gradient_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                if not torch.isfinite(gradient_norm):
                    raise RuntimeError(f"nonfinite gradient at epoch {epoch}, batch {batch_index}")
                optimizer.step()

        rows = evaluate(
            model, perceptual, validation_loader, device, validation_taus,
            config["seed"] + 9001, args.max_val_batches,
        )
        selected = min(rows, key=lambda row: abs(row["tau"] - selection_tau))
        score = (
            config["stage2_lambda_mse"] * 10.0 ** (-selected["psnr"] / 10.0)
            + config["stage2_lambda_lpips"] * selected["lpips_vgg"]
        )
        is_best = score < best_score - 1e-6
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
        with table_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            for row in rows:
                writer.writerow({"epoch": epoch, **row, "best": "yes" if is_best else ""})
        save_checkpoint(output_dir / "latest.pt", model, optimizer, epoch, rows, args.checkpoint)
        if is_best:
            save_checkpoint(output_dir / "best.pt", model, optimizer, epoch, rows, args.checkpoint)
        print(
            f"epoch {epoch:03d} | best {'yes' if is_best else 'no'} | "
            f"meaningful {'yes' if meaningful else 'no'} | stale {stale} | score {score:.5f}",
            flush=True,
        )
        print(" tau |   bpp |  PSNR | LPIPS-VGG | rho | beta | noise-RMS | diversity", flush=True)
        for row in rows:
            print(
                f"{row['tau']:5.3f} | {row['bpp']:.4f} | {row['psnr']:5.2f} | "
                f"{row['lpips_vgg']:.4f} | {row['rho']:.3f} | "
                f"{row['beta_target']:.3f} | "
                f"{row['stochastic_rms']:.5f} | {row['pair_lpips_vgg']:.5f}",
                flush=True,
            )
        if epoch > 0 and stale >= args.patience:
            print(
                f"converged after {args.patience} epochs without "
                f"{100.0 * args.min_relative_improvement:.3f}% relative score improvement",
                flush=True,
            )
            break


if __name__ == "__main__":
    main()
