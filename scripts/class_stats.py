"""data.md §6: class statistics on splits/train.txt -> results/data_stats/.

pixel_freq.csv, image_freq.csv, class_freq.png, samples.png, summary.json (ignore_ratio), class_weights.json
"""
import csv
import json
import random
import sys
from multiprocessing.pool import ThreadPool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.constants import CLASS_NAMES, IGNORE, NUM_CLASSES, PALETTE  # noqa: E402
from src.datasets import make_dataset  # noqa: E402
from src.utils import ROOT, load_yaml  # noqa: E402
from src.visualize import mosaic, overlay, plt, tile  # noqa: E402


def main():
    data_cfg = load_yaml(ROOT / "configs/data.yaml")
    ds = make_dataset(data_cfg, "train", None)
    out = ROOT / "results/data_stats"
    out.mkdir(parents=True, exist_ok=True)

    hist = lambda i: np.bincount(ds.load(i)[1].numpy().ravel(), minlength=256)
    with ThreadPool(8) as pool:
        hists = np.stack(pool.map(hist, range(len(ds))))
    pix = hists.sum(0)
    cls_pix, img_cnt = pix[:NUM_CLASSES], (hists[:, :NUM_CLASSES] > 0).sum(0)
    p = cls_pix / cls_pix.sum()  # fraction of labelled (non-255) pixels
    w = 1 / np.log(1.02 + p)
    w = w / w.mean()

    with open(out / "pixel_freq.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["class", "pixels", "percent"]] + [
            [n, int(c), round(100 * q, 4)] for n, c, q in zip(CLASS_NAMES, cls_pix, p)])
    with open(out / "image_freq.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["class", "images", "percent_of_images"]] + [
            [n, int(c), round(100 * c / len(ds), 2)] for n, c in zip(CLASS_NAMES, img_cnt)])
    (out / "class_weights.json").write_text(json.dumps(
        {n: round(float(v), 4) for n, v in zip(CLASS_NAMES, w)}, indent=1), encoding="utf-8")
    summary = {"split": "train", "n_images": len(ds), "total_pixels": int(pix.sum()),
               "ignore_ratio_percent": round(100 * pix[IGNORE] / pix.sum(), 3)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")

    plt.figure(figsize=(11, 5))
    plt.bar(CLASS_NAMES, 100 * p, color=[np.array(c) / 255 for c in PALETTE], edgecolor="black")
    plt.yscale("log")
    plt.ylabel("% of labelled pixels (log)")
    plt.xticks(rotation=60, ha="right")
    plt.title(f"BDD100K seg train ({len(ds)} images), ignore = {summary['ignore_ratio_percent']}% of pixels")
    plt.tight_layout()
    plt.savefig(out / "class_freq.png", dpi=110)
    plt.close()

    tiles = []
    for i in sorted(random.Random(0).sample(range(len(ds)), 8)):
        img, mask = (t.numpy() for t in ds.load(i))
        tiles.append(tile(overlay(img.transpose(1, 2, 0), mask), ds.ids[i], (480, 270)))
    mosaic(tiles, 4).save(out / "samples.png")
    print(json.dumps(summary), "\nclass weights:", json.loads((out / "class_weights.json").read_text()))


if __name__ == "__main__":
    main()
