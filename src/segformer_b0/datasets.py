"""Ghép ảnh với mask gốc BDD100K theo stem và danh sách split chung."""

from hashlib import file_digest, sha256
import os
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


def validate_splits(directory, train_split="train"):
    ids = {split: set(read_ids(directory, split)) for split in EXPECTED}
    if any(len(ids[split]) != size for split, size in EXPECTED.items()):
        raise ValueError(f"Số ảnh trong split không khớp: { {k: len(v) for k, v in ids.items()} }")
    if ids["train"] & ids["minival"] or (ids["train"] | ids["minival"]) & ids["test"]:
        raise ValueError("Train, minival và test phải tách biệt.")
    if not ids["vis_ids"] <= ids["test"]:
        raise ValueError("vis_ids phải là tập con của test.")
    if train_split != "train":
        extended = set(read_ids(directory, train_split))
        if not ids["train"] <= extended:
            raise ValueError(f"{train_split} phải chứa đủ 6.500 ID của train gốc.")
        if extended & (ids["minival"] | ids["test"]):
            raise ValueError(f"{train_split} không được trùng ID với minival hoặc test.")


def resolve_extra_roots(cfg):
    raw = cfg.get("extra_data_root")
    if not raw:
        return []
    if isinstance(raw, (list, tuple)):
        return [Path(item) for item in raw if item]
    return [Path(item) for item in str(raw).split(os.pathsep) if item]


def paired_paths(cfg, split):
    root = Path(cfg["data_root"])
    folder = SOURCE[split]
    images = root / cfg["img_dir"] / folder
    masks = root / cfg["mask_dir"] / folder
    suffix = cfg["mask_suffix"]
    split_name = cfg.get("train_split", "train") if split == "train" else split
    ids = read_ids(cfg["splits_dir"], split_name)
    extra_roots = resolve_extra_roots(cfg) if split == "train" else []

    for stem in ids:
        img_path = images / f"{stem}.jpg"
        mask_path = masks / f"{stem}{suffix}"
        if not img_path.exists():
            for extra_root in extra_roots:
                cand_img = extra_root / cfg["img_dir"] / folder / f"{stem}.jpg"
                if cand_img.exists():
                    img_path = cand_img
                    mask_path = extra_root / cfg["mask_dir"] / folder / f"{stem}{suffix}"
                    break
        yield stem, img_path, mask_path


def sample_signature(samples):
    """Nhận diện split và nội dung mask để kiểm tra thống kê và checkpoint."""
    digest = sha256()
    for stem, image, mask in samples:
        # Mỗi lần giải nén ảnh có thể đổi mtime, nên chỉ dùng ID và cỡ file ảnh.
        digest.update(f"{stem}\t{image.stat().st_size}\t".encode())
        with mask.open("rb") as stream:
            digest.update(file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def read_mask(mask_path, shape):
    with Image.open(mask_path) as source:
        mask = np.array(source)
    if mask.shape != tuple(shape) or mask.dtype != np.uint8:
        raise ValueError(f"Mask sai kích thước hoặc không phải PNG 1 kênh uint8: {mask_path}")
    if np.any((mask >= NUM_CLASSES) & (mask != IGNORE)):
        raise ValueError(f"Mask có trainId ngoài 0–18/255: {mask_path}")
    return mask


def read_pair(image_path, mask_path, shape):
    with Image.open(image_path) as original:
        image = original.convert("RGB")
    if image.size != tuple(reversed(shape)):
        raise ValueError(f"Ảnh sai kích thước: {image_path}")
    return image, Image.fromarray(read_mask(mask_path, shape))

class BDDSegDataset(Dataset):
    def __init__(self, cfg, split, transform):
        self.samples = list(paired_paths(cfg, split))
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
