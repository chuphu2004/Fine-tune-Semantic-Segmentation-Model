"""One 19x19 confusion matrix over the whole split, at 720x1280, GT 255 ignored (pipeline.md §7)."""
import numpy as np
import torch

from .constants import CLASS_NAMES, IGNORE, NUM_CLASSES


def confusion(pred, gt, n=NUM_CLASSES):
    """rows = ground truth, cols = prediction."""
    keep = gt != IGNORE
    return torch.bincount(gt[keep] * n + pred[keep], minlength=n * n).reshape(n, n)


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


def summarize(conf, hist=None):
    """hist (optional, from ap_hist) adds pixel-level `map` + `per_class_ap`."""
    conf = np.asarray(conf, dtype=np.float64)
    tp, gt, pr = np.diag(conf), conf.sum(1), conf.sum(0)
    union = gt + pr - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = np.where(union > 0, tp / union, np.nan)
        acc = np.where(gt > 0, tp / gt, np.nan)
    clean = lambda v: None if np.isnan(v) else float(v)  # JSON has no NaN
    res = {"miou": clean(np.nanmean(iou)), "pixel_acc": clean(tp.sum() / conf.sum()),
           "macc": clean(np.nanmean(acc)),
           "per_class": {n: clean(v) for n, v in zip(CLASS_NAMES, iou)},
           "per_class_acc": {n: clean(v) for n, v in zip(CLASS_NAMES, acc)},
           "nan_classes": [n for n, v in zip(CLASS_NAMES, iou) if np.isnan(v)]}
    if hist is not None:
        ap = average_precision(hist)
        res["map"] = clean(np.nanmean(ap))
        res["per_class_ap"] = {n: clean(v) for n, v in zip(CLASS_NAMES, ap)}
    return res
