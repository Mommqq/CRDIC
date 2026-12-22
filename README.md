<div align="center">

<h1>Conditional Residual Decomposition<br>for Distributed Image Compression</h1>

<p>
  <a href="https://mommqq.github.io/guojunxu/">Guojun Xu</a> ·
  Yaning Xie ·
  Mingyang Zhang ·
  Tangzhi Teng ·
  Jianwen Xiang ·
  Yanchao Yang ·
  <a href="https://junwzhou.github.io/zh/">Junwei Zhou</a><sup>*</sup>
</p>

<p>Wuhan University of Technology, Wuhan, China &nbsp;·&nbsp; <sup>*</sup> Corresponding author</p>

<p>
  <a href="https://openreview.net/forum?id=uC7jTkyBnD"><img src="https://img.shields.io/badge/ICLR-2027-1d4ed8?style=flat-square" alt="ICLR 2027"></a>
  <a href="https://mommqq.github.io/CRDIC-project/"><img src="https://img.shields.io/badge/Project-Page-0f766e?style=flat-square" alt="Project Page"></a>
  <a href="https://openreview.net/forum?id=uC7jTkyBnD"><img src="https://img.shields.io/badge/Paper-OpenReview-8b1e24?style=flat-square" alt="OpenReview"></a>
  <a href="https://arxiv.org/abs/2612.32081"><img src="https://img.shields.io/badge/arXiv-2612.32081-b31b1b?style=flat-square" alt="arXiv"></a>
  <a href="https://github.com/Mommqq/CRDIC/releases/tag/v1.0-weights"><img src="https://img.shields.io/badge/Weights-v1.0-2563eb?style=flat-square" alt="Pretrained Weights"></a>
</p>

<p>
  <a href="#abstract">Abstract</a> ·
  <a href="#results">Results</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#pretrained-models">Pretrained Models</a> ·
  <a href="#data-and-training">Data &amp; Training</a> ·
  <a href="#citation">Citation</a> ·
  <a href="#related-work">Related Work</a>
</p>

</div>

---

Distributed image compression uses correlated side information at the decoder to reduce transmission. We study how to separate the residual predictable from side information from the uncertainty that remains after decoding. CRDIC uses this decomposition for deterministic reconstruction and controllable stochastic restoration, achieving strong rate–distortion and perceptual performance on KITTI Stereo, Cityscapes, and InStereo2K.

<p align="center">
  <img src="assets/model.png" width="98%" alt="CRDIC architecture">
</p>

<p align="center"><em>CRDIC combines a target codec, side-information-assisted reconstruction, and a stochastic residual branch.</em></p>

## Abstract

In distributed image compression (DIC), the compressed target representation and decoder-only side information (SI) jointly determine the reconstruction. However, existing DIC methods do not explicitly characterize the residual that remains after the compressed target representation and SI have both been used. As a result, they do not distinguish the content that can be inferred from SI from the remaining residual that cannot be determined by the available conditions, motivating generative modeling. To achieve this separation, we apply a conditional-expectation projection to the residual left by the compressed target representation, isolating the component predictable from SI from an orthogonal remainder after joint decoding. This orthogonal decomposition yields a variance partition in which the explained fraction defines SI reliability, while the remaining variance determines the minimum MSE of deterministic reconstruction. Building on this decomposition, we propose a DIC method with Conditional Residual Decomposition (CRDIC), which estimates how much the utilized SI reduces the residual left by the compressed target representation and converts this reduction into a spatial estimate of the residual remaining after joint decoding. The deterministic branch uses the SI-predictable residual component to refine the conditional reconstruction, while a stochastic branch models the remaining residual with an amplitude determined by its estimated scale. An antithetic odd projection further suppresses noise-independent corrections in the stochastic branch. Experiments on KITTI Stereo, Cityscapes, and InStereo2K demonstrate superior reconstruction fidelity and perceptual quality across multiple bitrates.

## Results

<p align="center">
  <img src="assets/performance.png" width="98%" alt="Rate-distortion and perceptual comparisons">
</p>

<p align="center"><em>Rate–distortion and perceptual comparisons across KITTI Stereo, Cityscapes, and InStereo2K.</em></p>

<p align="center">
  <img src="assets/visual_comparison.png" width="98%" alt="Reconstruction examples">
</p>

<p align="center"><em>Reconstruction examples on Cityscapes and InStereo2K.</em></p>

## Installation

Python 3.10 and a CUDA-enabled PyTorch installation are recommended. Install the dependencies with:

```bash
pip install -r requirements.txt
```

## Pretrained Models

Some checkpoints were lost following server disk problems. The available models, including an additional KITTI bitrate point, can be downloaded below.

| Dataset | Checkpoint |
| :--- | :--- |
| InStereo2K | [rate_0p010_stage3.pt](https://github.com/Mommqq/CRDIC/releases/download/v1.0-weights/rate_0p010_stage3.pt) |
| InStereo2K | [rate_0p080_stage3.pt](https://github.com/Mommqq/CRDIC/releases/download/v1.0-weights/rate_0p080_stage3.pt) |
| InStereo2K | [rate_0p150_stage3.pt](https://github.com/Mommqq/CRDIC/releases/download/v1.0-weights/rate_0p150_stage3.pt) |
| InStereo2K | [rate_0p250_stage3.pt](https://github.com/Mommqq/CRDIC/releases/download/v1.0-weights/rate_0p250_stage3.pt) |
| KITTI Stereo | [rate_0p045_stage3_candidate.pt](https://github.com/Mommqq/CRDIC/releases/download/v1.0-weights/rate_0p045_stage3_candidate.pt) |

The files contain model parameters under the `model` key:

```python
import json
import torch
from crdic.training import make_model

with open("configs/train.json") as f:
    config = json.load(f)
model = make_model(config)
checkpoint = torch.load("rate_0p080_stage3.pt", map_location="cpu", weights_only=True)
model.load_state_dict(checkpoint["model"], strict=True)
model.eval()
```

## Data and Training

### Datasets

Data preparation for KITTI Stereo and Cityscapes follows [NDIC-CAM](https://github.com/ipc-lab/NDIC-CAM).

**KITTI Stereo** — Download the image pairs from [KITTI 2012](http://www.cvlibs.net/download.php?file=data_stereo_flow_multiview.zip) and [KITTI 2015](http://www.cvlibs.net/download.php?file=data_scene_flow_multiview.zip), then organize them as follows:

```bash
unzip data_stereo_flow_multiview.zip # KITTI 2012
mkdir -p datasets/KITTI/data_stereo_flow_multiview
mv training testing datasets/KITTI/data_stereo_flow_multiview

unzip data_scene_flow_multiview.zip # KITTI 2015
mkdir -p datasets/KITTI/data_scene_flow_multiview
mv training testing datasets/KITTI/data_scene_flow_multiview
```

**Cityscapes** — Download `leftImg8bit_trainvaltest.zip` and `rightImg8bit_trainvaltest.zip` from [Cityscapes](https://www.cityscapes-dataset.com/downloads/), then run:

```bash
mkdir -p datasets/Cityscapes
unzip leftImg8bit_trainvaltest.zip
mv leftImg8bit datasets/Cityscapes
unzip rightImg8bit_trainvaltest.zip
mv rightImg8bit datasets/Cityscapes
```

**InStereo2K** — Download the dataset from [InStereo2K](https://github.com/YuhuaXu/StereoDataset) and place it under `datasets/InStereo2K/`.

Expected layout (set paths in `configs/train.json`):

```text
datasets/
├── KITTI/                              # paths listed in splits/data_paths
├── Cityscapes/
│   ├── leftImg8bit/{train,val,test}/<city>/*_leftImg8bit.png
│   └── rightImg8bit/{train,val,test}/<city>/*_rightImg8bit.png
└── InStereo2K/
    ├── part*/<scene>/{left,right}.png
    └── test/test/<scene>/{left,right}.png
```

KITTI pair lists under `splits/data_paths` alternate target and side-image paths relative to the KITTI root.

### Training

Train the target codec with `train_stage1.py`, the deterministic side-information model with `train_stage2.py`, and the stochastic residual branch with `train_stage3.py`. Each stage accepts `--config`, `--dataset`, and `--output`. Stage 1 also takes `--target-bpp`; stages 2 and 3 take `--checkpoint` pointing to the preceding stage's best checkpoint.

```bash
python train_stage1.py --config configs/train.json --dataset instereo2k --target-bpp 0.08 --output runs/instereo2k/stage1
python train_stage2.py --config configs/train.json --dataset instereo2k --checkpoint runs/instereo2k/stage1/best.pt --output runs/instereo2k/stage2
python train_stage3.py --config configs/train.json --dataset instereo2k --checkpoint runs/instereo2k/stage2/best.pt --output runs/instereo2k/stage3
```

## Citation

```bibtex
@inproceedings{xu2027crdic,
  title     = {Conditional Residual Decomposition for Distributed Image Compression},
  author    = {Xu, Guojun and Xie, Yaning and Zhang, Mingyang and
               Teng, Tangzhi and Xiang, Jianwen and
               Yang, Yanchao and Zhou, Junwei},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## Related Work

If you are interested in distributed image compression, please also check out our previous works:

| Method | Venue | Links |
| :--- | :---: | :--- |
| **CODIC** | IEEE TMM 2026 | [GitHub](https://github.com/Mommqq/CODIC) · [DOI](https://doi.org/10.1109/TMM.2026.3718254) |
| **MDIC** | CVPR 2026 | [GitHub](https://github.com/Mommqq/MDIC) · [Project Page](https://mommqq.github.io/MDIC-proj/) · [arXiv](https://arxiv.org/abs/2605.22061) |
| **SPDIC** | DCC 2027 | [GitHub](https://github.com/Mommqq/SPDIC) · [Project Page](https://mommqq.github.io/SPDIC-Demo/) · [arXiv](https://arxiv.org/abs/2612.32005) |

We welcome discussion and collaboration. Visit our [team homepage](https://junwzhou.github.io/zh/) and [personal homepage](https://mommqq.github.io/guojunxu/) to learn more about our work.
