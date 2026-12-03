"""data.md §4: verify images/masks before the first training on a machine. Exit code 1 on any FAIL.

python scripts/check_data.py [--n-masks 500]     # default: every mask
"""
import argparse
import random
import sys
from multiprocessing.pool import ThreadPool
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import load_yaml, resolve  # noqa: E402

EXPECTED = {"train": 7000, "val": 1000}
ALLOWED = set(range(19)) | {255}


def bad_mask(path, shape):
    m = np.array(Image.open(path))  # no .convert("RGB"): values must be trainIds
    if m.shape != shape:
        return f"{path.name}: shape {m.shape}"
    extra = set(np.flatnonzero(np.bincount(m.ravel(), minlength=256)).tolist()) - ALLOWED
    return f"{path.name}: values {sorted(extra)[:5]}" if extra else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--n-masks", type=int, default=0, help="random masks per split to read (0 = all)")
    a = ap.parse_args()
    cfg = load_yaml(resolve(a.config))
    root, suffix, shape = resolve(cfg["data_root"]), cfg.get("mask_suffix", ".png"), tuple(cfg["orig_size"])
    fails = []

    def check(ok, msg):
        print("OK  " if ok else "FAIL", msg, flush=True)
        if not ok:
            fails.append(msg)

    rng = random.Random(0)
    for split, n in EXPECTED.items():
        img_dir, mask_dir = root / cfg["img_dir"] / split, root / cfg["mask_dir"] / split
        imgs = {p.stem for p in img_dir.glob("*.jpg")}
        masks = {p.name[:-len(suffix)] for p in mask_dir.glob(f"*{suffix}")}
        check(len(imgs) == n, f"{split}: {len(imgs)} images in {img_dir} (expect {n})")
        check(len(masks) == n, f"{split}: {len(masks)} masks in {mask_dir} (expect {n})")
        check(imgs == masks, f"{split}: 1-1 pairing ({len(imgs - masks)} images without mask, "
                             f"{len(masks - imgs)} masks without image)")
        stems = sorted(imgs & masks)
        sample = rng.sample(stems, min(a.n_masks, len(stems))) if a.n_masks else stems
        with ThreadPool(8) as pool:
            bad = [b for b in pool.imap_unordered(lambda s: bad_mask(mask_dir / f"{s}{suffix}", shape), sample) if b]
        check(not bad, f"{split}: {len(sample)} masks are 2-D {shape} with values in 0-18/255"
                       + (f" - {len(bad)} bad, e.g. {bad[:3]}" if bad else ""))
        shapes = {np.array(Image.open(img_dir / f"{s}.jpg")).shape for s in rng.sample(stems, min(20, len(stems)))}
        check(shapes == {shape + (3,)}, f"{split}: 20 random images have shape {shape + (3,)} (got {shapes})")
    print("ALL OK" if not fails else f"{len(fails)} FAIL")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
