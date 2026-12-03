"""Đếm tần suất lớp và pixel ignore trên nguồn train đang dùng."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.constants import CLASS_NAMES, IGNORE, NUM_CLASSES
from src.datasets import paired_paths, read_pair
from src.utils import data_config, write_json


def write_csv(path, count_name, counts, fractions):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["class", count_name, "fraction"])
        writer.writerows(zip(CLASS_NAMES, counts, fractions))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="configs/data.yaml")
    parser.add_argument("--out", type=Path, default=Path("results/data_stats"))
    args = parser.parse_args()
    cfg = data_config(args.data)
    pairs = list(paired_paths(cfg, "train"))
    pixels = np.zeros(NUM_CLASSES, dtype=np.int64)
    images = np.zeros(NUM_CLASSES, dtype=np.int64)
    ignored = 0
    tiles = []
    for _, image_path, mask_path in pairs:
        image, mask = read_pair(image_path, mask_path, cfg["orig_size"])
        counts = np.bincount(np.asarray(mask).ravel(), minlength=256)
        pixels += counts[:NUM_CLASSES]
        images += counts[:NUM_CLASSES] > 0
        ignored += int(counts[IGNORE])
        if len(tiles) < 8:
            from src.visualize import overlay
            tiles.append(overlay(np.asarray(image), np.asarray(mask)).resize((320, 180)))
    if not pixels.sum():
        raise ValueError("Tập train không có pixel hợp lệ.")

    args.out.mkdir(parents=True, exist_ok=True)
    pixel_fraction = pixels / pixels.sum()
    write_csv(args.out / "pixel_freq.csv", "pixels", pixels, pixel_fraction)
    write_csv(args.out / "image_freq.csv", "images", images, images / len(pairs))
    write_json(args.out / "summary.json", {
        "train_source": cfg["train_source"], "n_images": len(pairs),
        "ignore_ratio": ignored / (ignored + int(pixels.sum())),
    })
    weights = 1 / np.log(1.02 + pixel_fraction)
    write_json(args.out / "class_weights.json", dict(zip(CLASS_NAMES, (weights / weights.mean()).tolist())))

    grid = Image.new("RGB", (320 * 4, 180 * ((len(tiles) + 3) // 4)))
    for index, tile in enumerate(tiles):
        grid.paste(tile, (index % 4 * 320, index // 4 * 180))
    grid.save(args.out / "samples.png")
    figure, axis = plt.subplots(figsize=(12, 5), layout="constrained")
    present = pixel_fraction > 0
    axis.bar(np.asarray(CLASS_NAMES)[present], 100 * pixel_fraction[present])
    axis.set_yscale("log")
    axis.set_ylabel("% pixel hợp lệ")
    axis.tick_params(axis="x", labelrotation=45)
    figure.savefig(args.out / "class_freq.png", dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    main()
