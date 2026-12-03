"""One 19x19 confusion matrix over the whole split, at 720x1280, GT 255 ignored (pipeline.md §7)."""
import numpy as np
import torch

from .constants import CLASS_NAMES, IGNORE, NUM_CLASSES


def confusion(pred, gt, n=NUM_CLASSES):
    """rows = ground truth, cols = prediction."""
    keep = gt != IGNORE
    return torch.bincount(gt[keep] * n + pred[keep], minlength=n * n).reshape(n, n)


def summarize(conf):
    conf = np.asarray(conf, dtype=np.float64)
    tp, gt, pr = np.diag(conf), conf.sum(1), conf.sum(0)
    union = gt + pr - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = np.where(union > 0, tp / union, np.nan)
        acc = np.where(gt > 0, tp / gt, np.nan)
    clean = lambda v: None if np.isnan(v) else float(v)  # JSON has no NaN
    return {"miou": clean(np.nanmean(iou)), "pixel_acc": clean(tp.sum() / conf.sum()),
            "macc": clean(np.nanmean(acc)),
            "per_class": {n: clean(v) for n, v in zip(CLASS_NAMES, iou)},
            "per_class_acc": {n: clean(v) for n, v in zip(CLASS_NAMES, acc)},
            "nan_classes": [n for n, v in zip(CLASS_NAMES, iou) if np.isnan(v)]}
