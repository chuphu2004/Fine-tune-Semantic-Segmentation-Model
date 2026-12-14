"""Tính IoU bằng confusion matrix tích lũy trên toàn bộ split."""

import numpy as np
import torch

from .constants import CLASS_NAMES, IGNORE, NUM_CLASSES


def confusion(prediction, target):
    valid = target != IGNORE
    bins = NUM_CLASSES * target[valid] + prediction[valid]
    return torch.bincount(bins, minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)


AP_BINS = 1000  # shortcut: scores binned to 1e-3 so AP streams over ~1e9 pixels; raise if AP needs > 3 decimals


def ap_hist(prob, gt, n=NUM_CLASSES, bins=AP_BINS):
    """prob (B, n, H, W) class probabilities, gt (B, H, W) -> (n, 2, bins) int64 histograms of prob[c]
    over pixels with gt != c ([0]) and gt == c ([1]); GT 255 ignored. Summable across batches."""
    keep = gt != IGNORE
    pos = gt[keep]
    out = torch.empty(n, 2, bins, dtype=torch.long, device=prob.device)
    for c in range(n):
        b = (prob[:, c][keep] * bins).long().clamp_(0, bins - 1)
        out[c] = torch.bincount((pos == c).long() * bins + b, minlength=2 * bins).view(2, bins)
    return out


def average_precision(hist):
    """(n, 2, bins) from ap_hist -> per-class pixel AP (NaN when the class has no GT pixel).
    Sweep the threshold from the top bin down: AP = sum(precision_k * new_positives_k) / n_pos."""
    h = np.asarray(hist, dtype=np.float64)[:, :, ::-1]
    fp, tp = h[:, 0].cumsum(1), h[:, 1].cumsum(1)
    npos = tp[:, -1]
    with np.errstate(invalid="ignore", divide="ignore"):
        prec = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        return np.where(npos > 0, (prec * h[:, 1]).sum(1) / npos, np.nan)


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
