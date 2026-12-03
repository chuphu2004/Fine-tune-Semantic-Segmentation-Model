"""Visualization on the fixed splits/vis_ids.txt images (pipeline.md §9).

python -m src.visualize --run-name <run>          -> results/<run>/vis/
python -m src.visualize --compare <run1> <run2>   -> results/compare/
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from .constants import CLASS_NAMES, IGNORE, PALETTE  # noqa: E402
from .datasets import make_dataset  # noqa: E402
from .evaluate import load_run, predict  # noqa: E402
from .transforms import build_transforms  # noqa: E402
from .utils import ROOT, ckpt_dir, load_yaml  # noqa: E402

LUT = np.zeros((256, 3), np.uint8)  # ignore (255) -> black
LUT[:len(PALETTE)] = PALETTE
FONT = ImageFont.load_default(16)


def overlay(img, mask, alpha=0.5):
    out = img.astype(np.float32)
    keep = mask != IGNORE
    out[keep] = out[keep] * (1 - alpha) + LUT[mask][keep] * alpha
    return out.astype(np.uint8)


def error_map(pred, gt):
    out = np.full(gt.shape + (3,), 128, np.uint8)  # correct = gray
    out[pred != gt] = (255, 0, 0)
    out[gt == IGNORE] = 0
    return out


def tile(arr, title, size, categorical=False):
    im = Image.fromarray(arr).resize(size, Image.NEAREST if categorical else Image.BILINEAR)
    d = ImageDraw.Draw(im)
    d.rectangle(d.textbbox((4, 4), title, font=FONT), fill=(0, 0, 0))
    d.text((4, 4), title, fill=(255, 255, 255), font=FONT)
    return im


def mosaic(tiles, cols):
    w, h = tiles[0].size
    rows = (len(tiles) + cols - 1) // cols
    canvas = Image.new("RGB", (w * cols, h * rows))
    for i, t in enumerate(tiles):
        canvas.paste(t, ((i % cols) * w, (i // cols) * h))
    return canvas


def vis_dataset(run):
    cfg = load_yaml(ROOT / "results" / run / "config.yaml")
    return cfg, make_dataset(cfg["data"], "vis_ids", build_transforms(cfg)[1])


def save_pred(pred, path):
    im = Image.fromarray(pred)
    im.putpalette(LUT.flatten().tolist())  # L -> P: viewable, still holds trainIds
    im.save(path)


def vis_preds(run):
    """argmax predictions for vis_ids, cached as palette PNGs in results/<run>/vis/preds/ (recomputed if stale).
    Ensemble runs: written by src.ensemble, never recomputed here."""
    cfg, ds = vis_dataset(run)
    pred_dir = ROOT / "results" / run / "vis" / "preds"
    paths = [pred_dir / f"{s}.png" for s in ds.ids]
    best = None if cfg.get("pretrained_only") or cfg.get("ensemble") else ckpt_dir(cfg) / "best.pt"
    fresh = all(p.exists() for p in paths) and (best is None or best.stat().st_mtime < min(
        p.stat().st_mtime for p in paths))
    if not fresh:
        assert not cfg.get("ensemble"), f"{run}: predictions missing, run src.ensemble first"
        pred_dir.mkdir(parents=True, exist_ok=True)
        cfg, model, _ = load_run(run)
        for i, p in enumerate(paths):
            img, mask, _ = ds[i]
            pred = predict(model, img[None].cuda(), mask.shape, cfg["hw"]["precision"]).argmax(1)[0]
            save_pred(pred.byte().cpu().numpy(), p)
    return ds, {s: np.array(Image.open(p)) for s, p in zip(ds.ids, paths)}


def metrics_of(run):
    """Prefer test metrics, fall back to minival. -> (split, metrics dict) or (None, None)."""
    for split in ("test", "minival"):
        p = ROOT / "results" / run / f"metrics_{split}.json"
        if p.exists():
            return split, json.loads(p.read_text(encoding="utf-8"))
    return None, None


def iou_values(m):
    return [m["per_class"][n] or 0.0 for n in CLASS_NAMES]  # None (class absent) drawn as 0


def visualize_run(run):
    out = ROOT / "results" / run / "vis"
    ds, preds = vis_preds(run)
    for i, stem in enumerate(ds.ids):
        img, gt = (t.numpy() for t in ds.load(i))
        img, pred = img.transpose(1, 2, 0), preds[stem]
        size = (640, 360)
        mosaic([tile(img, stem, size), tile(overlay(img, gt), "ground truth", size),
                tile(overlay(img, pred), "prediction", size),
                tile(error_map(pred, gt), "error: gray ok, red wrong, black ignore", size, True)], 2
               ).save(out / f"grid_{stem}.png")
    split, m = metrics_of(run)
    if m:
        plt.figure(figsize=(11, 5))
        plt.bar(CLASS_NAMES, iou_values(m), color=[np.array(c) / 255 for c in PALETTE], edgecolor="black")
        plt.xticks(rotation=60, ha="right")
        plt.ylim(0, 1)
        plt.ylabel("IoU")
        plt.title(f"{run} - {split} mIoU {m['miou']:.4f}")
        plt.tight_layout()
        plt.savefig(out / "per_class_iou.png", dpi=110)
        plt.close()
        conf = np.load(ROOT / "results" / run / f"confusion_{split}.npy").astype(np.float64)
        norm = conf / np.maximum(conf.sum(1, keepdims=True), 1)
        plt.figure(figsize=(9, 8))
        plt.imshow(norm, cmap="viridis", vmin=0, vmax=1)
        plt.colorbar(fraction=0.046)
        plt.xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=90)
        plt.yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
        plt.xlabel("prediction")
        plt.ylabel("ground truth")
        plt.title(f"{run} - {split} confusion (row-normalized)")
        plt.tight_layout()
        plt.savefig(out / f"confusion_{split}.png", dpi=110)
        plt.close()
    print(f"{run}: {len(ds)} grids + charts ({split or 'no metrics yet'}) in {out}")


def compare(runs):
    out = ROOT / "results" / "compare"
    out.mkdir(parents=True, exist_ok=True)
    preds = {r: vis_preds(r)[1] for r in runs}
    _, ds = vis_dataset(runs[0])
    size = (400, 225)
    for i, stem in enumerate(ds.ids):
        img, gt = (t.numpy() for t in ds.load(i))
        mosaic([tile(img.transpose(1, 2, 0), stem, size), tile(LUT[gt], "GT", size, True)]
               + [tile(LUT[preds[r][stem]], r, size, True) for r in runs], 2 + len(runs)).save(
            out / f"compare_{stem}.png")
    scored = [(r, *metrics_of(r)) for r in runs]
    scored = [s for s in scored if s[2]]
    if scored:
        x, width = np.arange(len(CLASS_NAMES)), 0.8 / len(scored)
        plt.figure(figsize=(14, 5))
        for k, (r, split, m) in enumerate(scored):
            plt.bar(x + k * width, iou_values(m), width, label=f"{r} ({split})")
        plt.xticks(x + 0.4 - width / 2, CLASS_NAMES, rotation=60, ha="right")
        plt.ylabel("IoU")
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(out / "per_class_compare.png", dpi=110)
        plt.close()
        plt.figure(figsize=(max(6, 1.6 * len(scored)), 4))
        bars = plt.bar([f"{r}\n({s})" for r, s, _ in scored], [m["miou"] for _, _, m in scored])
        plt.bar_label(bars, fmt="%.4f")
        plt.ylabel("mIoU")
        plt.xticks(fontsize=7)
        plt.tight_layout()
        plt.savefig(out / "leaderboard.png", dpi=110)
        plt.close()
    print(f"compare {runs}: {len(ds)} images in {out}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run-name")
    g.add_argument("--compare", nargs="+")
    a = ap.parse_args(argv)
    visualize_run(a.run_name) if a.run_name else compare(a.compare)


if __name__ == "__main__":
    main()
