"""Shared train / eval transforms (data.md §7). Inputs: uint8 image [3,H,W], uint8 mask [H,W]."""
import random

import torch
import torch.nn.functional as nnf
import torchvision.transforms.v2 as T
import torchvision.transforms.v2.functional as F

from .constants import IGNORE

BILINEAR, NEAREST = T.InterpolationMode.BILINEAR, T.InterpolationMode.NEAREST


def normalize(img, mean, std):
    return F.normalize(img.float().div_(255), mean, std)


def short_side_size(h, w, short):
    s = short / min(h, w)
    return round(h * s), round(w * s)


class TrainTransform:
    def __init__(self, base_short, crop_size, mean, std, scale=(0.5, 2.0), cat_max_ratio=0.75):
        self.base_short, self.crop, self.mean, self.std = base_short, tuple(crop_size), mean, std
        self.scale, self.cat_max_ratio = scale, cat_max_ratio
        self.jitter = T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05)

    def __call__(self, img, mask):
        h, w = mask.shape
        # steps 1 (short side = base_short) and 2 (random scale) fused: same output size, one interpolation
        size = short_side_size(h, w, self.base_short * random.uniform(*self.scale))
        img = F.resize(img, list(size), interpolation=BILINEAR, antialias=True)
        mask = F.resize(mask[None], list(size), interpolation=NEAREST)[0]
        img, mask = self.random_crop(img, mask)
        if random.random() < 0.5:
            img, mask = img.flip(-1), mask.flip(-1)
        if random.random() < 0.5:
            img = self.jitter(img)
        return normalize(img, self.mean, self.std), mask.long()

    def random_crop(self, img, mask):
        ch, cw = self.crop
        ph, pw = max(ch - mask.shape[0], 0), max(cw - mask.shape[1], 0)
        if ph or pw:  # pad bottom/right: image 0, mask 255
            img = nnf.pad(img, (0, pw, 0, ph), value=0)
            mask = nnf.pad(mask, (0, pw, 0, ph), value=IGNORE)
        h, w = mask.shape
        for _ in range(10):  # cat_max_ratio: retry while one class covers > 75% of the labelled crop pixels
            y, x = random.randint(0, h - ch), random.randint(0, w - cw)
            crop = mask[y:y + ch, x:x + cw]
            cnt = torch.bincount(crop[crop != IGNORE].long())
            cnt = cnt[cnt > 0]
            if len(cnt) > 1 and cnt.max() < self.cat_max_ratio * cnt.sum():
                break
        return img[:, y:y + ch, x:x + cw], crop


class EvalTransform:
    """Image resized to eval_short; mask kept at native 720x1280 (logits are upsampled to it)."""

    def __init__(self, eval_short, mean, std):
        self.short, self.mean, self.std = eval_short, mean, std

    def __call__(self, img, mask):
        img = F.resize(img, list(short_side_size(*img.shape[-2:], self.short)), interpolation=BILINEAR,
                       antialias=True)
        return normalize(img, self.mean, self.std), mask.long()


def build_transforms(cfg):
    mean = cfg["model"].get("mean", cfg["data"]["mean"])
    std = cfg["model"].get("std", cfg["data"]["std"])
    hw = cfg["hw"]
    return (TrainTransform(hw["base_short"], hw["crop_size"], mean, std),
            EvalTransform(hw.get("eval_short") or hw["base_short"], mean, std))
