"""BDD100K semantic segmentation dataset: image <-> mask paired by file stem (data.md §2)."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.io import ImageReadMode, read_image

from .utils import resolve

# which original BDD folder each split file draws from (data.md §0)
SOURCE = {"train": "train", "minival": "train", "test": "val", "vis_ids": "val"}


def read_ids(split_file):
    return [s for s in Path(split_file).read_text(encoding="utf-8").split() if s]


class BDDSegDataset(Dataset):
    def __init__(self, split_file, img_dir, mask_dir, transform, mask_suffix=".png"):
        self.ids = read_ids(split_file)
        self.img_dir, self.mask_dir = Path(img_dir), Path(mask_dir)
        self.transform, self.mask_suffix = transform, mask_suffix

    def __len__(self):
        return len(self.ids)

    def load(self, i):
        """Raw uint8 image [3,H,W] and mask [H,W] (trainId, 255 = ignore). Mask is never converted to RGB."""
        stem = self.ids[i]
        img = read_image(str(self.img_dir / f"{stem}.jpg"), ImageReadMode.RGB)
        mask = torch.from_numpy(np.array(Image.open(self.mask_dir / f"{stem}{self.mask_suffix}")))
        return img, mask

    def __getitem__(self, i):
        img, mask = self.transform(*self.load(i))
        return img, mask, self.ids[i]


def make_dataset(data_cfg, split, transform):
    root, src = resolve(data_cfg["data_root"]), SOURCE[split]
    return BDDSegDataset(resolve(data_cfg["splits_dir"]) / f"{split}.txt", root / data_cfg["img_dir"] / src,
                         root / data_cfg["mask_dir"] / src, transform, data_cfg.get("mask_suffix", ".png"))
