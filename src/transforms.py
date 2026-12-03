"""Augmentation đồng bộ ảnh/mask và giữ ground truth native khi đánh giá."""

import random

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import torch

from .constants import IGNORE, NUM_CLASSES


def resize_short(image, short, interpolation):
    scale = short / min(image.size)
    size = tuple(max(1, round(side * scale)) for side in image.size)
    return image.resize(size, interpolation)


class SegTransform:
    def __init__(self, data, hw, train=False):
        self.train = train
        self.short = hw["base_short"] if train else hw.get("eval_short") or hw["base_short"]
        self.crop = tuple(hw["crop_size"])
        self.mean = torch.tensor(data["mean"]).view(3, 1, 1)
        self.std = torch.tensor(data["std"]).view(3, 1, 1)

    def __call__(self, image, mask, seed=None):
        if self.train:
            image, mask = self.augment(image, mask, random.Random(seed))
        else:
            image = resize_short(image, self.short, Image.Resampling.BILINEAR)
        values = torch.from_numpy(np.array(image)).permute(2, 0, 1).float().div_(255)
        return (values - self.mean) / self.std, torch.from_numpy(np.array(mask, dtype=np.int64))

    def augment(self, image, mask, rng):
        short = max(1, round(self.short * rng.uniform(0.5, 2.0)))
        image = resize_short(image, short, Image.Resampling.BILINEAR)
        mask = mask.resize(image.size, Image.Resampling.NEAREST)
        height, width = self.crop
        pad = (0, 0, max(0, width - image.width), max(0, height - image.height))
        image = ImageOps.expand(image, border=pad, fill=0)
        mask = ImageOps.expand(mask, border=pad, fill=IGNORE)

        # Ưu tiên crop chứa nhiều lớp. Khi ảnh chỉ có một lớp, giữ crop có nhãn tốt nhất.
        best_box, best_score = None, (False, 0.0)
        for _ in range(10):
            x, y = rng.randint(0, image.width - width), rng.randint(0, image.height - height)
            box = (x, y, x + width, y + height)
            counts = np.bincount(np.asarray(mask.crop(box)).ravel(), minlength=256)[:NUM_CLASSES]
            valid = counts.sum()
            if valid and counts.max() / valid <= 0.75:
                best_box = box
                break
            score = (valid > 0, float(valid))
            if best_box is None or score > best_score:
                best_box, best_score = box, score
        image, mask = image.crop(best_box), mask.crop(best_box)
        if rng.random() < 0.5:
            image, mask = ImageOps.mirror(image), ImageOps.mirror(mask)
        if rng.random() < 0.5:
            for enhancer in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
                image = enhancer(image).enhance(rng.uniform(0.8, 1.2))
            hsv = np.array(image.convert("HSV"))
            hue = (hsv[:, :, 0].astype(np.int16) + round(rng.uniform(-0.05, 0.05) * 255)) % 256
            hsv[:, :, 0] = hue
            image = Image.fromarray(hsv, mode="HSV").convert("RGB")
        return image, mask
