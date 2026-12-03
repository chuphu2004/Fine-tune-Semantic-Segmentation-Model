"""Tính IoU bằng confusion matrix tích lũy trên toàn bộ split."""

import numpy as np
import torch

from .constants import CLASS_NAMES, IGNORE, NUM_CLASSES


def confusion(prediction, target):
    valid = target != IGNORE
    bins = NUM_CLASSES * target[valid] + prediction[valid]
    return torch.bincount(bins, minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)


def summarize(matrix):
    true = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    matched = np.diag(matrix)
    union = true + predicted - matched
    ious = {
        cls: float(matched[i] / union[i]) if union[i] else None
        for i, cls in enumerate(CLASS_NAMES)
    }
    present = [value for value in ious.values() if value is not None]
    if not present:
        raise ValueError("Không có pixel hợp lệ để tính metric.")
    return {
        "miou": float(np.mean(present)),
        "pixel_acc": float(matched.sum() / true.sum()),
        "macc": float(np.mean(matched[true > 0] / true[true > 0])),
        "per_class": ious,
        "nan_classes": [cls for cls, value in ious.items() if value is None],
    }
