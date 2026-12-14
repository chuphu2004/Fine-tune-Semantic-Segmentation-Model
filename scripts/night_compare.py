"""Side-by-side of two runs on the real-night images of bonus_test (ACDC + NightCity, time_group toi), for slides.

Per-image mIoU for both runs -> results/compare_night/scores.csv; grids (image | GT | run A | run B) of the
--top images where B gains most over A and the --worst where it loses most (named so the selection is visible).

python scripts/night_compare.py [--runs <A> <B>] [--top 6] [--worst 2]
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.datasets import make_dataset  # noqa: E402
from src.evaluate import load_run, predict  # noqa: E402
from src.metrics import confusion, summarize  # noqa: E402
from src.transforms import build_transforms  # noqa: E402
from src.visualize import mosaic, overlay, tile  # noqa: E402

OUT = ROOT / "results" / "compare_night"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs=2, default=["segformer_b2__gpu_12g__PHU", "segformer_b2__gpu_12g__PHUBNREAL"])
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--worst", type=int, default=2)
    a = ap.parse_args()
    man = json.loads((ROOT / "data_bn_fn1/test/manifest.json").read_text(encoding="utf-8"))["pairs"]
    ids = sorted(Path(p["image"]).stem for p in man
                 if p["time_group"] == "toi" and Path(p["image"]).stem.startswith(("acdc", "nightcity")))
    assert ids, "no real-night images in bonus_test"
    members = [load_run(r)[:2] for r in a.runs]
    ds = make_dataset(members[0][0]["data"], "bonus_test", build_transforms(members[0][0])[1])
    ds.ids = ids
    tfs = [build_transforms(cfg)[1] for cfg, _ in members]
    rows, preds = [], {}
    with torch.no_grad():
        for i, stem in enumerate(ids):
            img, gt = (t.numpy() for t in ds.load(i))
            ps, scores = [], []
            for (cfg, model), tf in zip(members, tfs):
                x, m = tf(*ds.load(i))
                p = predict(model, x[None].cuda(), m.shape, cfg["hw"]["precision"]).argmax(1)[0]
                scores.append(summarize(confusion(p[None], m[None].cuda()).cpu().numpy())["miou"])
                ps.append(p.byte().cpu().numpy())
            preds[stem] = ps
            rows.append((stem, *scores, scores[1] - scores[0]))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "scores.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["stem", f"miou_{a.runs[0]}", f"miou_{a.runs[1]}", "gain"])
        w.writerows(sorted(rows, key=lambda r: -r[3]))
    ranked = sorted(rows, key=lambda r: -r[3])
    picks = [("best", k, r) for k, r in enumerate(ranked[:a.top], 1)] + \
            [("worst", k, r) for k, r in enumerate(ranked[::-1][:a.worst], 1)]
    size = (640, 360)
    short = [r.split("__")[-1] for r in a.runs]
    for kind, k, (stem, sa, sb, gain) in picks:
        img, gt = (t.numpy() for t in ds.load(ids.index(stem)))
        img = img.transpose(1, 2, 0)
        pa, pb = preds[stem]
        mosaic([tile(img, stem, size), tile(overlay(img, gt), "ground truth", size),
                tile(overlay(img, pa), f"{short[0]} mIoU {sa:.3f}", size),
                tile(overlay(img, pb), f"{short[1]} mIoU {sb:.3f}", size)], 2
               ).save(OUT / f"{kind}{k}_{gain:+.3f}_{stem}.png")
    mean = [sum(r[j] for r in rows) / len(rows) for j in (1, 2)]
    print(f"{len(ids)} real-night images, mean per-image mIoU {short[0]} {mean[0]:.4f} {short[1]} {mean[1]:.4f}; "
          f"{sum(r[3] > 0 for r in rows)} improved; {len(picks)} grids in {OUT}")


if __name__ == "__main__":
    main()
