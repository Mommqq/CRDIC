# CRDIC

Official training code for **Conditional Residual Decomposition for Distributed Image Compression**.

CRDIC separates the residual left by the compressed target representation into an SI-predictable component and a remaining stochastic component. The deterministic path incorporates aligned, reliability-gated side information. A single-pass stochastic branch models the unresolved residual with a scale controlled by the estimated reliability and the inference parameter `tau`.

[Project page](https://mommqq.github.io/CRDIC-project/) · Paper (coming soon)

## Release scope

This repository contains the model, dataset adapters, configuration, and the two training stages used by CRDIC. It intentionally excludes datasets, checkpoints, reconstructions, evaluation scripts, ablation code, and experiment-management utilities.

## Repository layout

```text
CRDIC/
├── configs/
│   └── train.json
├── crdic/
│   ├── __init__.py
│   ├── data.py
│   ├── losses.py
│   ├── model.py
│   ├── reproducibility.py
│   └── training.py
├── train_stage1.py
├── train_stage2.py
├── requirements.txt
└── README.md
```

## Environment

Python 3.10 or later and a CUDA-enabled PyTorch installation are recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\\Scripts\\activate`.

## Data preparation

Update the relative dataset locations in `configs/train.json`. The expected layouts are:

```text
datasets/
├── KITTI/
├── Cityscapes/
│   ├── leftImg8bit/{train,val}/<city>/*_leftImg8bit.png
│   └── rightImg8bit/{train,val}/<city>/*_rightImg8bit.png
└── InStereo2K/
    ├── part*/<scene>/{left,right}.png
    └── test/test/<scene>/{left,right}.png
```

KITTI uses pair lists under:

```text
splits/data_paths/KITTI_stereo_train.txt
splits/data_paths/KITTI_stereo_val.txt
splits/data_paths/KITTI_stereo_test.txt
```

Each KITTI list alternates a target-image path and its paired side-image path. Paths are relative to the KITTI root. InStereo2K has no separate validation set; its official test split is used for validation during training.

## Two-stage training

### Stage 1: deterministic conditional reconstruction

Stage 1 trains the target codec, entropy model, side-information alignment, reliability prediction, and deterministic conditional decoder. The stochastic branch is frozen and `tau=0`.

```bash
python train_stage1.py \
  --config configs/train.json \
  --dataset kitti_stereo \
  --target-bpp 0.05 \
  --output runs/kitti_0p05/stage1
```

An optional initialization checkpoint can be supplied with `--checkpoint`. When omitted, the model is initialized from scratch. Only `latest.pt` and `best.pt` are retained.

### Stage 2: stochastic residual learning

Stage 2 loads the best Stage-1 checkpoint, freezes the complete deterministic path, and trains only the stochastic residual branch. The control value is sampled uniformly from the configured `tau_min` and `tau_max` interval.

```bash
python train_stage2.py \
  --config configs/train.json \
  --dataset kitti_stereo \
  --checkpoint runs/kitti_0p05/stage1/best.pt \
  --output runs/kitti_0p05/stage2
```

Use the same commands with `cityscapes` or `instereo2k` for the other datasets. Train separate Stage-1 models for different target bitrates.

## Reproducibility

The default configuration uses seed `20260807` and deterministic PyTorch settings. Validation is performed after every epoch. Training stops after the configured patience interval without a meaningful improvement, and each stage stores only its latest and best checkpoints.

## Citation

```bibtex
@article{xu2026crdic,
  title   = {Conditional Residual Decomposition for Distributed Image Compression},
  author  = {Xu, Guojun and Xiang, Jianwen and Zhang, Mingyang and Teng, Tanzhi and Zhou, Junwei},
  journal = {Under review},
  year    = {2026}
}
```
