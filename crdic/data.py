"""Read-only adapters for the three stereo-pair datasets."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from .reproducibility import loader_generator, seed_worker


def _image_to_tensor(image: Image.Image, size: tuple[int, int]) -> Tensor:
    height, width = size
    resized = image.convert("RGB").resize(
        (width, height),
        resample=Image.Resampling.BILINEAR,
    )
    array = np.asarray(resized, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def _center_crop(image: Image.Image, height: int, width: int) -> Image.Image:
    image_width, image_height = image.size
    left = max((image_width - width) // 2, 0)
    top = max((image_height - height) // 2, 0)
    return image.crop(
        (
            left,
            top,
            min(left + width, image_width),
            min(top + height, image_height),
        )
    )


class StereoPairDataset(Dataset[dict[str, object]]):
    """One interface over KITTI Stereo, Cityscapes, and InStereo2K."""

    def __init__(
        self,
        dataset_name: str,
        root: str | Path,
        split: str,
        image_size: tuple[int, int],
        split_root: str | Path | None = None,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError(f"unsupported split: {split}")
        self.dataset_name = dataset_name
        self.root = Path(root)
        self.split = split
        self.image_size = image_size
        self.training = split == "train"
        if dataset_name == "kitti_stereo":
            if split_root is None:
                raise ValueError("KITTI requires split_root")
            self.pairs = self._kitti_pairs(Path(split_root), split)
        elif dataset_name == "cityscapes":
            self.pairs = self._cityscapes_pairs(split)
        elif dataset_name == "instereo2k":
            self.pairs = self._instereo_pairs(split)
        else:
            raise ValueError(f"unsupported dataset: {dataset_name}")
        if not self.pairs:
            raise RuntimeError(f"no image pairs found for {dataset_name}/{split}")

    def _kitti_pairs(self, split_root: Path, split: str) -> list[tuple[Path, Path]]:
        list_path = split_root / "data_paths" / f"KITTI_stereo_{split}.txt"
        relative = [
            line.strip()
            for line in list_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(relative) % 2:
            raise ValueError(f"odd number of KITTI paths: {list_path}")
        return [
            (self.root / left, self.root / right)
            for left, right in zip(relative[0::2], relative[1::2])
        ]

    def _cityscapes_pairs(self, split: str) -> list[tuple[Path, Path]]:
        left_root = self.root / "leftImg8bit" / split
        right_root = self.root / "rightImg8bit" / split
        pairs = []
        for left in sorted(left_root.glob("*/*_leftImg8bit.png")):
            relative = left.relative_to(left_root)
            right_name = left.name.replace("_leftImg8bit.png", "_rightImg8bit.png")
            right = right_root / relative.parent / right_name
            if right.is_file():
                pairs.append((left, right))
        return pairs

    def _instereo_training_pairs(self) -> list[tuple[Path, Path]]:
        pairs = []
        for part in sorted(self.root.glob("part*")):
            if not part.is_dir():
                continue
            for item in sorted(part.iterdir()):
                left = item / "left.png"
                right = item / "right.png"
                if left.is_file() and right.is_file():
                    pairs.append((left, right))
        return pairs

    def _instereo_pairs(self, split: str) -> list[tuple[Path, Path]]:
        if split in {"val", "test"}:
            test_root = self.root / "test" / "test"
            return [
                (item / "left.png", item / "right.png")
                for item in sorted(test_root.iterdir())
                if (item / "left.png").is_file() and (item / "right.png").is_file()
            ]
        return self._instereo_training_pairs()

    def _prepare(self, image: Image.Image) -> Tensor:
        if self.dataset_name == "kitti_stereo":
            image = _center_crop(image, 370, 740)
        return _image_to_tensor(image, self.image_size)

    def __getitem__(self, index: int) -> dict[str, object]:
        source_path, side_path = self.pairs[index]
        with Image.open(source_path) as source_image:
            source = self._prepare(source_image)
        with Image.open(side_path) as side_image:
            side = self._prepare(side_image)
        if self.training and random.random() < 0.5:
            source = torch.flip(source, dims=(-1,))
            side = torch.flip(side, dims=(-1,))
        return {
            "source": source,
            "side": side,
            "index": index,
            "source_path": str(source_path),
            "side_path": str(side_path),
        }

    def __len__(self) -> int:
        return len(self.pairs)


def make_datasets(config: dict, dataset_name: str) -> dict[str, StereoPairDataset]:
    root = config["paths"][dataset_name]
    image_size = tuple(config["image_sizes"][dataset_name])
    return {
        split: StereoPairDataset(
            dataset_name=dataset_name,
            root=root,
            split=split,
            image_size=image_size,
            split_root=config["paths"]["split_root"],
        )
        for split in ("train", "val", "test")
    }


def make_loader(
    dataset: StereoPairDataset,
    config: dict,
    split: str,
) -> DataLoader:
    batch_size = (
        config["batch_size"] if split == "train" else config["eval_batch_size"]
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=split == "train",
        num_workers=config["workers"],
        pin_memory=True,
        # Recreate workers at each epoch so restoring the loader generator
        # reproduces augmentation RNG streams after an interrupted run.
        persistent_workers=False,
        worker_init_fn=seed_worker,
        generator=loader_generator(config["seed"], split),
        drop_last=split == "train",
    )


def dataset_manifest(
    datasets: dict[str, StereoPairDataset],
) -> dict[str, object]:
    manifest: dict[str, object] = {}
    path_sets: dict[str, set[str]] = {}
    for split, dataset in datasets.items():
        paths = {str(path) for pair in dataset.pairs for path in pair}
        path_sets[split] = paths
        missing = [
            str(path)
            for pair in dataset.pairs
            for path in pair
            if not path.is_file()
        ]
        manifest[split] = {
            "pairs": len(dataset),
            "missing": missing,
        }
    manifest["overlap"] = {
        "train_val": len(path_sets["train"] & path_sets["val"]),
        "train_test": len(path_sets["train"] & path_sets["test"]),
        "val_test": len(path_sets["val"] & path_sets["test"]),
    }
    manifest["protocol"] = {
        "validation_reuses_test_split": (
            datasets["train"].dataset_name == "instereo2k"
        )
    }
    return manifest
