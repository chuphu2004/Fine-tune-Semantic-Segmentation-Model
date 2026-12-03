"""Tạo lưới ảnh, biểu đồ IoU và confusion matrix từ 24 ID cố định."""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
import torch

from .constants import CLASS_NAMES, IGNORE, PALETTE
from .datasets import BDDSegDataset, read_ids
from .evaluate import load_run, read_metrics
from .models import logits_at
from .transforms import SegTransform
from .utils import run_dir

LUT = np.zeros((256, 3), dtype=np.uint8)
LUT[:len(PALETTE)] = PALETTE


def overlay(image, mask):
    rgb = image.copy()
    valid = mask != IGNORE
    rgb[valid] = (image[valid].astype(np.float32) * 0.5 + LUT[mask[valid]] * 0.5).astype(np.uint8)
    return Image.fromarray(rgb)


def grid(panels, caption, out):
    width, height = 560, 315
    figure = Image.new("RGB", (width * 2, (height + 28) * 2 + 24), (22, 30, 40))
    draw = ImageDraw.Draw(figure)
    for index, (label, image) in enumerate(panels):
        x, y = index % 2 * width, index // 2 * (height + 28)
        draw.text((x + 12, y + 7), label, fill="white")
        figure.paste(image.resize((width, height), Image.Resampling.BILINEAR), (x, y + 28))
    draw.text((12, figure.height - 18), caption, fill="white")
    figure.save(out)


@torch.inference_mode()
def predictions(name, device):
    cfg, model, _ = load_run(name, device)
    data, hw = cfg["data"], cfg["hw"]
    transform = SegTransform(data, hw)
    dataset = BDDSegDataset(data, "vis_ids", transform)
    output = run_dir(name) / "vis"
    output.mkdir(parents=True, exist_ok=True)
    masks = {}
    for index in range(len(dataset)):
        photo, truth, stem = dataset.raw(index)
        image, target = np.asarray(photo), np.asarray(truth)
        values, _ = transform(photo, truth)
        scores = logits_at(model, values[None].to(device), target.shape, hw["precision"])
        prediction = scores.argmax(1)[0].cpu().numpy().astype(np.uint8)
        masks[stem] = prediction
        errors = np.full((*target.shape, 3), 110, dtype=np.uint8)
        errors[target != prediction] = (215, 42, 46)
        errors[target == IGNORE] = 0
        grid(
            [("Anh goc", photo), ("Ground truth", overlay(image, target)),
             ("Du doan", overlay(image, prediction)), ("Sai: do | Bo qua: den", Image.fromarray(errors))],
            stem, output / f"grid_{stem}.png",
        )
    return cfg, dataset, masks


def save_metric_figures(name, split):
    out = run_dir(name) / "vis"
    metrics = read_metrics(name, split)
    matrix = np.load(run_dir(name) / f"confusion_{split}.npy")
    figure, axis = plt.subplots(figsize=(12, 5), layout="constrained")
    axis.bar(CLASS_NAMES, [metrics["per_class"][cls] or 0 for cls in CLASS_NAMES])
    axis.set(ylim=(0, 1), ylabel="IoU", title=f"{name} · {split} · mIoU {metrics['miou']:.2%}")
    axis.tick_params(axis="x", labelrotation=45)
    figure.savefig(out / "per_class_iou.png", dpi=150)
    plt.close(figure)

    totals = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, totals, out=np.zeros(matrix.shape), where=totals > 0)
    figure, axis = plt.subplots(figsize=(10, 9), layout="constrained")
    plotted = axis.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
    ticks = list(range(len(CLASS_NAMES)))
    axis.set(xticks=ticks, yticks=ticks, yticklabels=CLASS_NAMES,
             xlabel="Dự đoán", ylabel="Nhãn chuẩn")
    axis.set_xticklabels(CLASS_NAMES, rotation=60, ha="right")
    figure.colorbar(plotted, ax=axis)
    figure.savefig(out / f"confusion_{split}.png", dpi=150)
    plt.close(figure)


def compare(baseline, pilot, split, device):
    base_cfg, _, base_masks = predictions(baseline, device)
    cfg, dataset, pilot_masks = predictions(pilot, device)
    if read_ids(base_cfg["data"]["splits_dir"], "vis_ids") != read_ids(cfg["data"]["splits_dir"], "vis_ids"):
        raise ValueError("Baseline và pilot phải dùng cùng vis_ids.")
    for name in (baseline, pilot):
        save_metric_figures(name, split)
    out = run_dir(pilot) / "vis" / "compare"
    out.mkdir(exist_ok=True)

    figure, axis = plt.subplots(figsize=(13, 5), layout="constrained")
    positions = np.arange(len(CLASS_NAMES))
    for offset, label, name in ((-0.19, "Baseline", baseline), (0.19, "Pilot", pilot)):
        result = read_metrics(name, split)
        values = np.array([result["per_class"][cls] for cls in CLASS_NAMES], dtype=float)
        axis.bar(positions + offset, values, width=0.38, label=f"{label} ({result['miou']:.2%} mIoU)")
    axis.set(xticks=positions, ylabel="IoU", ylim=(0, 1))
    axis.set_xticklabels(CLASS_NAMES, rotation=45, ha="right")
    axis.legend()
    figure.savefig(out / "per_class_compare.png", dpi=150)
    plt.close(figure)

    for index in range(len(dataset)):
        photo, truth, stem = dataset.raw(index)
        image = np.asarray(photo)
        grid(
            [("Anh goc", photo), ("Ground truth", overlay(image, np.asarray(truth))),
             ("Baseline", overlay(image, base_masks[stem])), ("Pilot", overlay(image, pilot_masks[stem]))],
            stem, out / f"compare_{stem}.png",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run-name")
    group.add_argument("--compare", nargs=2, metavar=("BASELINE", "PILOT"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    if args.compare:
        compare(*args.compare, "test", device)
    else:
        predictions(args.run_name, device)
        save_metric_figures(args.run_name, "test")


if __name__ == "__main__":
    main()
