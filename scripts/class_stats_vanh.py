"""Đếm tần suất lớp và pixel ignore trên tập train BDD100K."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.segformer_b0.constants import CLASS_NAMES, IGNORE, NUM_CLASSES
from src.segformer_b0.datasets import paired_paths, read_mask, sample_signature
from src.segformer_b0.utils import data_config, run_dir, write_json


def write_csv(path, count_name, counts, fractions):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["class", count_name, "fraction"])
        writer.writerows(zip(CLASS_NAMES, counts, fractions))


def print_findings(summary):
    print(f"Train: {summary['n_images']} ảnh, pixel ignore: {summary['ignore_ratio']:.2%}.")
    entries = (
        ("Phổ biến", summary["common_classes"]), ("Ít pixel nhất", summary["rare_classes"]),
    )
    for title, classes in entries:
        print(f"{title}: " + ", ".join(
            f"{name} {summary['pixel_fraction'][name]:.3%} ({summary['train_coverage'][name]} ảnh)"
            for name in classes
        ))
    scarce = [f"{name}: {count}" for name, count in summary["minival_coverage"].items() if count < 3]
    if scarce:
        print("Minival có dưới 3 ảnh ở các lớp: " + ", ".join(scarce))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="configs/data_b0.yaml")
    parser.add_argument("--out", type=Path, default=run_dir("data_stats"))
    args = parser.parse_args()
    cfg = data_config(args.data)
    pairs = list(paired_paths(cfg, "train"))
    minival = list(paired_paths(cfg, "minival"))
    signatures = {"train_sha256": sample_signature(pairs), "minival_sha256": sample_signature(minival)}
    summary_path = args.out / "summary.json"
    outputs = ("class_weights.json", "pixel_freq.csv", "image_freq.csv",
               "class_coverage.csv", "samples.png", "class_freq.png")
    if summary_path.is_file() and all((args.out / name).is_file() for name in outputs):
        previous = json.loads(summary_path.read_text(encoding="utf-8"))
        if all(previous.get(key) == value for key, value in signatures.items()):
            print(f"Dùng lại thống kê khớp dữ liệu: {args.out}")
            print_findings(previous)
            return

    pixels = np.zeros(NUM_CLASSES, dtype=np.int64)
    images = np.zeros(NUM_CLASSES, dtype=np.int64)
    minival_images = np.zeros(NUM_CLASSES, dtype=np.int64)
    ignored = 0
    tiles = []
    for _, image_path, mask_path in pairs:
        mask = read_mask(mask_path, cfg["orig_size"])
        counts = np.bincount(mask.ravel(), minlength=256)
        pixels += counts[:NUM_CLASSES]
        images += counts[:NUM_CLASSES] > 0
        ignored += int(counts[IGNORE])
        if len(tiles) < 8:
            from src.segformer_b0.visualize import overlay
            with Image.open(image_path) as source:
                image = np.asarray(source.convert("RGB"))
            tiles.append(overlay(image, mask).resize((320, 180)))
    if not pixels.sum() or not minival:
        raise ValueError("Cần pixel hợp lệ trên train và ảnh trên minival.")

    # Minival chỉ dùng để báo số ảnh có từng lớp. Trọng số bên dưới chỉ lấy từ train.
    for _, _, mask_path in minival:
        counts = np.bincount(read_mask(mask_path, cfg["orig_size"]).ravel(), minlength=256)
        minival_images += counts[:NUM_CLASSES] > 0

    args.out.mkdir(parents=True, exist_ok=True)
    pixel_fraction = pixels / pixels.sum()
    write_csv(args.out / "pixel_freq.csv", "pixels", pixels, pixel_fraction)
    write_csv(args.out / "image_freq.csv", "images", images, images / len(pairs))

    # Trọng số log nghịch đảo theo data.md, chuẩn hóa trung bình về 1.
    weights = 1 / np.log(1.02 + pixel_fraction)
    write_json(args.out / "class_weights.json", dict(zip(CLASS_NAMES, (weights / weights.mean()).tolist())))
    with (args.out / "class_coverage.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["class", "train_pixel_fraction", "train_images", "minival_images"])
        writer.writerows(zip(CLASS_NAMES, pixel_fraction, images, minival_images))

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

    by_frequency = [CLASS_NAMES[index] for index in np.argsort(pixels, kind="stable")]
    common = by_frequency[int((pixels == 0).sum()):][::-1]
    summary = {
        "dataset": "BDD100K", "n_images": len(pairs), **signatures,
        "ignore_ratio": ignored / (ignored + int(pixels.sum())),
        "pixel_fraction": dict(zip(CLASS_NAMES, pixel_fraction.tolist())),
        "train_coverage": dict(zip(CLASS_NAMES, images.tolist())),
        "minival_coverage": dict(zip(CLASS_NAMES, minival_images.tolist())),
        "common_classes": common[:4],
        "rare_classes": by_frequency[:4],
    }
    write_json(summary_path, summary)
    print_findings(summary)


if __name__ == "__main__":
    main()
