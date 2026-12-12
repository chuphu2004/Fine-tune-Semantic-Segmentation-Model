"""Augmentation đồng bộ ảnh/mask và giữ ground truth native khi đánh giá."""

import random

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import torch

from .constants import CLASS_NAMES, IGNORE, NUM_CLASSES

RARE_CROP_WEIGHTS = (
    (CLASS_NAMES.index("train"), 25.0),
    (CLASS_NAMES.index("motorcycle"), 8.0),
    (CLASS_NAMES.index("rider"), 8.0),
    (CLASS_NAMES.index("bicycle"), 6.0),
    (CLASS_NAMES.index("traffic light"), 5.0),
    (CLASS_NAMES.index("bus"), 3.0),
    (CLASS_NAMES.index("traffic sign"), 3.0),
    (CLASS_NAMES.index("wall"), 2.0),
    (CLASS_NAMES.index("pole"), 1.5),
)


def resize_short(image, short, interpolation):
    scale = short / min(image.size)
    size = tuple(max(1, round(side * scale)) for side in image.size)
    return image.resize(size, interpolation)


class SegTransform:
    def __init__(self, data, hw, train=False):
        self.train = train
        self.focus = hw.get("light_crop", False)
        self.rare_crop = hw.get("rare_crop", False)
        custom_rare = hw.get("rare_crop_weights")
        if custom_rare:
            self.rare_weights = tuple((CLASS_NAMES.index(name), float(w)) for name, w in custom_rare.items())
            self.has_custom_rare = True
        else:
            self.rare_weights = RARE_CROP_WEIGHTS
            self.has_custom_rare = False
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
        # Chế độ rare_crop: ưu tiên các lớp hiếm theo trọng số (train > moto/rider/bike > đèn/biển/xe buýt...).
        if self.rare_crop:
            rare_rng = random.Random()
            rare_rng.setstate(rng.getstate())
            rare_rng.seed(rare_rng.getrandbits(64))
            mask_arr = np.asarray(mask)
            present_counts = np.bincount(mask_arr.ravel(), minlength=256)[:NUM_CLASSES]
            candidates = [(cid, weight) for cid, weight in self.rare_weights if present_counts[cid] > 0]
            if candidates:
                has_train = (not self.has_custom_rare) and present_counts[CLASS_NAMES.index("train")] > 0
                trigger_prob = 0.85 if has_train else (0.70 if self.has_custom_rare else 0.65)
                if rare_rng.random() < trigger_prob:
                    target_cid = rare_rng.choices(
                        [cid for cid, _ in candidates],
                        weights=[weight for _, weight in candidates],
                        k=1,
                    )[0]
                    indices = np.flatnonzero(mask_arr == target_cid)
                    if indices.size:
                        y, x = divmod(int(indices[rare_rng.randrange(indices.size)]), mask.width)
                        left = rare_rng.randint(max(0, x - width + 1), min(x, mask.width - width))
                        top = rare_rng.randint(max(0, y - height + 1), min(y, mask.height - height))
                        best_box = (left, top, left + width, top + height)
        # Với một nửa số ảnh có đèn, đặt cửa sổ crop chứa một pixel đèn còn lại sau resize.
        elif self.focus:
            focus_rng = random.Random()
            focus_rng.setstate(rng.getstate())
            focus_rng.seed(focus_rng.getrandbits(64))
            if focus_rng.random() < 0.5:
                indices = np.flatnonzero(np.asarray(mask) == CLASS_NAMES.index("traffic light"))
                if indices.size:
                    y, x = divmod(int(indices[focus_rng.randrange(indices.size)]), mask.width)
                    left = focus_rng.randint(max(0, x - width + 1), min(x, mask.width - width))
                    top = focus_rng.randint(max(0, y - height + 1), min(y, mask.height - height))
                    best_box = (left, top, left + width, top + height)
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
