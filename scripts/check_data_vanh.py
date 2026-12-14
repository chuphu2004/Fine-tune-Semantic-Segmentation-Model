"""Kiểm tra split chung, ghép ảnh/mask và trainId trước khi train."""

import argparse
from pathlib import Path
import random

from src.segformer_b0.datasets import paired_paths, read_ids, read_pair, resolve_extra_roots, validate_splits
from src.segformer_b0.utils import data_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="configs/data_b0.yaml")
    parser.add_argument("--n-masks", type=int, default=0, help="Số mask gốc mỗi split cần đọc, 0 = tất cả")
    args = parser.parse_args()
    if args.n_masks < 0:
        parser.error("--n-masks phải >= 0")
    cfg = data_config(args.data)
    train_split = cfg.get("train_split", "train")
    validate_splits(cfg["splits_dir"], train_split)

    root = Path(cfg["data_root"])
    extra_roots = resolve_extra_roots(cfg)
    expected = {
        "train": set(read_ids(cfg["splits_dir"], train_split)) | set(read_ids(cfg["splits_dir"], "minival")),
        "val": set(read_ids(cfg["splits_dir"], "test")),
    }
    for source, ids in expected.items():
        roots = [root, *extra_roots] if source == "train" and extra_roots else [root]
        images = {
            p.stem for base in roots
            for p in (base / cfg["img_dir"] / source).glob("*.jpg")
        }
        suffix = cfg["mask_suffix"]
        masks = {
            p.name.removesuffix(suffix) for base in roots
            for p in (base / cfg["mask_dir"] / source).glob(f"*{suffix}")
        }
        mismatch = (not ids <= images or not ids <= masks) if extra_roots and source == "train" else (images != ids or masks != ids)
        if mismatch:
            raise ValueError(
                f"{source}: cần {len(ids)} ID trong split chung, có {len(images)} ảnh và "
                f"{len(masks)} mask. ID ảnh thiếu: {sorted(ids - images)[:5]}. "
                f"ID mask thiếu: {sorted(ids - masks)[:5]}."
            )

    rng = random.Random(42)
    for split in ("train", "minival", "test"):
        pairs = list(paired_paths(cfg, split))
        sample = rng.sample(pairs, min(args.n_masks, len(pairs))) if args.n_masks else pairs
        for _, image, mask in sample:
            read_pair(image, mask, cfg["orig_size"])
        print(f"OK {split}: {len(pairs)} cặp, đã kiểm tra pixel của {len(sample)} mask.")


if __name__ == "__main__":
    main()
