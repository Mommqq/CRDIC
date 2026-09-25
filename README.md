# CRDIC

Anonymous training implementation of Conditional Residual Decomposition for Distributed Image Compression.

CRDIC decomposes reconstruction into a target-only base, a deterministic side-information correction, and a reliability-guided stochastic residual. The stochastic branch uses a single forward pass and does not perform iterative diffusion sampling.

## Release scope

This repository contains only model definitions, dataset adapters, losses, reproducibility utilities, configuration, and training entry points. It excludes datasets, checkpoints, reconstructed images, evaluation artifacts, ablation code, and experiment-management scripts.

## Layout

```text
CRDIC/
|-- configs/
|   `-- train.json
|-- crdic/
|   |-- data.py
|   |-- losses.py
|   |-- model.py
|   |-- reproducibility.py
|   `-- training.py
|-- train_stage1.py
|-- train_stage2.py
|-- train_stage3.py
`-- requirements.txt
```

## Environment

Python 3.10 or later and a CUDA-enabled PyTorch installation are recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate`.

## Data preparation

Set the relative dataset locations in `configs/train.json`. The expected layout is:

```text
datasets/
|-- KITTI/
|-- Cityscapes/
|   |-- leftImg8bit/{train,val}/<city>/*_leftImg8bit.png
|   `-- rightImg8bit/{train,val}/<city>/*_rightImg8bit.png
`-- InStereo2K/
    |-- part*/<scene>/{left,right}.png
    `-- test/test/<scene>/{left,right}.png
```

KITTI pair lists are read from `splits/data_paths`. Each list alternates a target-image path and its paired side-image path. Paths are relative to the KITTI root. The official InStereo2K test split is also used for validation because the dataset does not provide a separate validation split.

## Three-stage training

Each bitrate is trained independently. Stage 2 loads Stage 1, and Stage 3 loads Stage 2.

### Stage 1: target-only base

Stage 1 trains only the target codec and entropy model. Its objective is the rate term plus pixel MSE for the target-only reconstruction.

```bash
python train_stage1.py \
  --config configs/train.json \
  --dataset kitti_stereo \
  --target-bpp 0.05 \
  --output runs/kitti_0p05/stage1
```

### Stage 2: deterministic side-information residual

Stage 2 freezes the Stage 1 target codec and trains the side encoder, alignment, RACS fusion, deterministic residual head, conditional scale, and reliability prediction. It uses MSE together with reliability and conditional-likelihood terms. LPIPS is monitored but is not optimized.

```bash
python train_stage2.py \
  --config configs/train.json \
  --dataset kitti_stereo \
  --checkpoint runs/kitti_0p05/stage1/best.pt \
  --output runs/kitti_0p05/stage2
```

### Stage 3: stochastic residual

Stage 3 freezes the complete deterministic model and trains only the RGRM stochastic branch. It samples `tau` uniformly from the configured interval and optimizes MSE plus VGG-LPIPS.

```bash
python train_stage3.py \
  --config configs/train.json \
  --dataset kitti_stereo \
  --checkpoint runs/kitti_0p05/stage2/best.pt \
  --output runs/kitti_0p05/stage3
```

Use `cityscapes` or `instereo2k` for the other datasets. The scripts keep only `latest.pt` and `best.pt` in each output directory.

## Reproducibility

The default configuration enables deterministic execution and fixed random seeds. Validation runs after every epoch. Early stopping is based on a stage-specific objective after the configured patience interval.
