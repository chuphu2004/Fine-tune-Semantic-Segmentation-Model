"""Kiểm tra split chung, ghép ảnh/mask và trainId trước khi train."""

import argparse
from pathlib import Path
import random

import numpy as np

from src.constants import IGNORE
from src.datasets import paired_paths, read_ids, read_pair, validate_splits
from src.utils import data_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="configs/data.yaml")
    parser.add_argument("--n-masks", type=int, default=0, help="Số mask gốc mỗi split cần đọc, 0 = tất cả")
    args = parser.parse_args()
    if args.n_masks < 0:
        parser.error("--n-masks phải >= 0")
    cfg = data_config(args.data)
    validate_splits(cfg["splits_dir"])

    root = Path(cfg["data_root"])
    expected = {
        "train": set(read_ids(cfg["splits_dir"], "train")) | set(read_ids(cfg["splits_dir"], "minival")),
        "val": set(read_ids(cfg["splits_dir"], "test")),
    }
    for source, ids in expected.items():
        images = {p.stem for p in (root / cfg["img_dir"] / source).glob("*.jpg")}
        suffix = cfg["mask_suffix"]
        masks = {
            p.name.removesuffix(suffix)
            for p in (root / cfg["mask_dir"] / source).glob(f"*{suffix}")
        }
        if images != ids or masks != ids:
            raise ValueError(
                f"{source}: cần {len(ids)} ID trong split chung, có {len(images)} ảnh và "
                f"{len(masks)} mask. ID ảnh thiếu: {sorted(ids - images)[:5]}. "
                f"ID mask thiếu: {sorted(ids - masks)[:5]}."
            )

    rng = random.Random(42)
    for split in ("train", "minival", "test"):
        pairs = list(paired_paths(cfg, split, train_source="official"))
        sample = rng.sample(pairs, min(args.n_masks, len(pairs))) if args.n_masks else pairs
        for _, image, mask in sample:
            read_pair(image, mask, cfg["orig_size"])
        print(f"OK {split}: {len(pairs)} cặp, đã kiểm tra pixel của {len(sample)} mask.")

    if cfg["train_source"] == "student":
        students = list(paired_paths(cfg, "train"))
        for _, image, mask in students:
            _, values = read_pair(image, mask, cfg["orig_size"])
            if not np.any(np.asarray(values) != IGNORE):
                raise ValueError(f"Mask học viên không có pixel được gán nhãn: {mask}")
        print(f"OK {len(students)} mask học viên, tất cả thuộc train.txt.")


if __name__ == "__main__":
    main()
