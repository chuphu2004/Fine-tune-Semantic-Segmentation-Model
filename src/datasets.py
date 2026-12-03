"""Ghép BDD100K theo stem và giữ mask học viên bên ngoài tập đánh giá."""

from pathlib import Path
import re

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from .constants import IGNORE, NUM_CLASSES

SOURCE = {"train": "train", "minival": "train", "test": "val", "vis_ids": "val"}
EXPECTED = {"train": 6500, "minival": 500, "test": 1000, "vis_ids": 24}


def read_ids(directory, split):
    ids = (Path(directory) / f"{split}.txt").read_text(encoding="utf-8").split()
    if len(ids) != len(set(ids)) or any(not re.fullmatch(r"[\w-]+", stem) for stem in ids):
        raise ValueError(f"Split {split} có ID trùng hoặc sai định dạng.")
    return ids


def validate_splits(directory):
    ids = {split: set(read_ids(directory, split)) for split in EXPECTED}
    if any(len(ids[split]) != size for split, size in EXPECTED.items()):
        raise ValueError(f"Số ảnh trong split không khớp: { {k: len(v) for k, v in ids.items()} }")
    if ids["train"] & ids["minival"] or (ids["train"] | ids["minival"]) & ids["test"]:
        raise ValueError("Train, minival và test phải tách biệt.")
    if not ids["vis_ids"] <= ids["test"]:
        raise ValueError("vis_ids phải là tập con của test.")


def paired_paths(cfg, split, train_source=None):
    root = Path(cfg["data_root"])
    folder = SOURCE[split]
    images = root / cfg["img_dir"] / folder
    masks = root / cfg["mask_dir"] / folder
    suffix = cfg["mask_suffix"]
    ids = read_ids(cfg["splits_dir"], split)

    if split == "train" and (train_source or cfg["train_source"]) == "student":
        masks, suffix = Path(cfg["student_mask_dir"]), cfg["student_mask_suffix"]
        available = {path.name.removesuffix(suffix) for path in masks.glob(f"*{suffix}") if path.is_file()}
        illegal = available.difference(ids)
        if illegal:
            raise ValueError(f"Mask học viên nằm ngoài train.txt: {', '.join(sorted(illegal)[:5])}")
        ids = [stem for stem in ids if stem in available]
        if not ids:
            raise ValueError(f"Không tìm thấy mask học viên có hậu tố {suffix} trong {masks}.")

    for stem in ids:
        yield stem, images / f"{stem}.jpg", masks / f"{stem}{suffix}"


def read_pair(image_path, mask_path, shape):
    with Image.open(image_path) as original:
        image = original.convert("RGB")
    with Image.open(mask_path) as source:
        mask = np.array(source)
    if image.size != tuple(reversed(shape)) or mask.shape != tuple(shape) or mask.dtype != np.uint8:
        raise ValueError(f"Cặp ảnh/mask sai kích thước hoặc mask không phải PNG 1 kênh uint8: {mask_path}")
    if np.any((mask >= NUM_CLASSES) & (mask != IGNORE)):
        raise ValueError(f"Mask có trainId ngoài 0–18/255: {mask_path}")
    return image, Image.fromarray(mask)


class BDDSegDataset(Dataset):
    def __init__(self, cfg, split, transform, train_source=None):
        self.samples = list(paired_paths(cfg, split, train_source))
        self.shape = cfg["orig_size"]
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def raw(self, index):
        stem, image, mask = self.samples[index]
        image, mask = read_pair(image, mask, self.shape)
        return image, mask, stem

    def __getitem__(self, index):
        # Sampler truyền seed riêng từng ảnh để augmentation lặp lại được khi resume.
        index, seed = index if isinstance(index, tuple) else (index, None)
        image, mask, stem = self.raw(index)
        image, mask = self.transform(image, mask, seed)
        return image, mask, stem
