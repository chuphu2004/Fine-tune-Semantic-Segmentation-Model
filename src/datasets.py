"""BDD100K semantic segmentation dataset: image <-> mask paired by file stem (data.md §2)."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import ConcatDataset, Dataset
from torchvision.io import ImageReadMode, read_image

from .utils import resolve

# which original BDD folder each split file draws from (data.md §0)
SOURCE = {"train": "train", "minival": "train", "test": "val", "vis_ids": "val"}
# team bonus data after QC (README §2): <BONUS_ROOT>/{train,val,test}/{images,label}; eval splits bonus_val, bonus_test
BONUS_ROOT = "data_bn_fn1"


def read_ids(split_file):
    return [s for s in Path(split_file).read_text(encoding="utf-8").split() if s]


class BDDSegDataset(Dataset):
    def __init__(self, ids, img_dir, mask_dir, transform, mask_suffix=".png"):
        self.ids = ids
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


def folder_dataset(folder, transform, mask_suffix, ids=None):
    """<folder>/images/<stem>.jpg paired with <folder>/label/<stem><mask_suffix> (data_bn_fn1 layout).
    `ids`: split file of stems to take (default: every image in the folder)."""
    folder = resolve(folder)
    if ids:
        ids = read_ids(resolve(ids))
        missing = [s for s in ids if not (folder / "images" / f"{s}.jpg").exists()
                   or not (folder / "label" / f"{s}{mask_suffix}").exists()]
        assert not missing, f"{len(missing)} ids without image/mask in {folder}, e.g. {missing[:3]}"
    else:
        ids = sorted(p.stem for p in (folder / "images").glob("*.jpg"))
    assert ids, f"no images in {folder / 'images'}"
    return BDDSegDataset(ids, folder / "images", folder / "label", transform, mask_suffix)


def make_dataset(data_cfg, split, transform):
    suffix = data_cfg.get("mask_suffix", ".png")
    if split.startswith("bonus_"):
        return folder_dataset(Path(BONUS_ROOT) / split.removeprefix("bonus_"), transform, suffix)
    root, src = resolve(data_cfg["data_root"]), SOURCE[split]
    ds = BDDSegDataset(read_ids(resolve(data_cfg["splits_dir"]) / f"{split}.txt"), root / data_cfg["img_dir"] / src,
                       root / data_cfg["mask_dir"] / src, transform, suffix)
    if split == "train" and data_cfg.get("extra_train"):
        # items: "<dir>" (every image) or {dir: <dir>, ids: <split file>}, e.g. [data_bn_fn1/train]
        extra = [e if isinstance(e, dict) else {"dir": e} for e in data_cfg["extra_train"]]
        ds = ConcatDataset([ds, *(folder_dataset(e["dir"], transform, suffix, e.get("ids")) for e in extra)])
    return ds
