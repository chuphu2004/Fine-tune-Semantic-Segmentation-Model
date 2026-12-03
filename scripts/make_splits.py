"""data.md §5: Data owner runs ONCE and commits splits/. Refuses to overwrite existing splits.

python scripts/make_splits.py [--data-root <data_root>] --seed 42 --minival-size 500
"""
import argparse
import random
import sys
from multiprocessing.pool import ThreadPool
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.constants import CLASS_NAMES, NUM_CLASSES  # noqa: E402
from src.utils import load_yaml, resolve  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--data-root", help="override data_root of the config")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--minival-size", type=int, default=500)
    ap.add_argument("--force", action="store_true", help="overwrite existing splits (only if the team agreed)")
    a = ap.parse_args()
    cfg = load_yaml(resolve(a.config))
    root = resolve(a.data_root or cfg["data_root"])
    out = resolve(cfg["splits_dir"])
    names = ["train", "minival", "test", "vis_ids"]
    if any((out / f"{n}.txt").exists() for n in names) and not a.force:
        sys.exit(f"{out} already has split files: never re-create them (data.md §5). Use --force only if agreed.")

    stems = lambda split: sorted(p.stem for p in (root / cfg["img_dir"] / split).glob("*.jpg"))
    train_all, test = stems("train"), stems("val")
    shuffled = train_all[:]
    random.Random(a.seed).shuffle(shuffled)
    minival, train = sorted(shuffled[:a.minival_size]), sorted(shuffled[a.minival_size:])
    vis = sorted(random.Random(7).sample(test, 24))
    assert not set(train) & set(minival) and not (set(train) | set(minival)) & set(test), "splits overlap"
    assert len(train) + len(minival) == len(train_all) == 7000 and len(test) == 1000, \
        (len(train), len(minival), len(test))

    out.mkdir(parents=True, exist_ok=True)
    for n, ids in zip(names, [train, minival, test, vis]):
        (out / f"{n}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
        print(f"{out / f'{n}.txt'}: {len(ids)}")

    suffix, mask_dir = cfg.get("mask_suffix", ".png"), root / cfg["mask_dir"] / "train"
    present = lambda s: np.bincount(np.array(Image.open(mask_dir / f"{s}{suffix}")).ravel(), minlength=256)[
        :NUM_CLASSES] > 0
    with ThreadPool(8) as pool:
        per_class = np.sum(pool.map(present, minival), axis=0)
    for name, k in zip(CLASS_NAMES, per_class):
        if k < 3:
            print(f"WARNING: class '{name}' appears in only {k} minival images (log it in data.md §9)")
    print("minival images per class:", dict(zip(CLASS_NAMES, per_class.tolist())))


if __name__ == "__main__":
    main()
