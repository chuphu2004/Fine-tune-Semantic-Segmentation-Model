"""Phân tích best.pt lần đầu trên minival và đo độ phủ của đèn sau crop trên train."""

import argparse
import os
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from random import Random
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image

from scripts.update_leaderboard_vanh import write_table
from src.segformer_b0.constants import CLASS_NAMES, IGNORE
from src.segformer_b0.datasets import BDDSegDataset
from src.segformer_b0.evaluate import load_run, loader_for
from src.segformer_b0.metrics import confusion, summarize
from src.segformer_b0.models import logits_at
from src.segformer_b0.transforms import SegTransform
from src.segformer_b0.utils import run_dir
from src.segformer_b0.visualize import grid, overlay


@contextmanager
def labels_stream(path):
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            entries = [n for n in archive.namelist() if n.endswith("bdd100k_labels_images_train.json")]
            if not entries:
                yield None
            else:
                with archive.open(entries[0]) as stream:
                    yield stream
    else:
        with path.open("rb") as stream:
            yield stream


def time_groups(path, ids):
    if path is None:
        return {}
    import ijson
    result = {}
    with labels_stream(path) as stream:
        if stream:
            for entry in ijson.items(stream, "item"):
                stem = Path(entry["name"]).stem
                if stem in ids:
                    result[stem] = entry.get("attributes", {}).get("timeofday") or "unknown"
    return result


def class_table(matrix):
    for i, name in enumerate(CLASS_NAMES):
        true, pred, tp = matrix[i].sum(), matrix[:, i].sum(), matrix[i, i]
        wrong = matrix[i].copy()
        wrong[i] = 0
        yield (name, int(true), int(pred), tp / pred if pred else None, tp / true if true else None,
               CLASS_NAMES[wrong.argmax()] if wrong.any() else "", int(wrong.max()))


def audit_crops(cfg, output):
    data, hw = cfg["data"], cfg["hw"]
    dataset = BDDSegDataset(data, "train", None)
    variants = [SegTransform(data, dict(hw, light_crop=focus), train=True) for focus in (False, True)]
    rows = []
    light = CLASS_NAMES.index("traffic light")
    for idx in Random(42).sample(range(len(dataset)), min(256, len(dataset))):
        photo, mask, stem = dataset.raw(idx)
        original = np.count_nonzero(np.asarray(mask) == light)
        if original:
            counts = []
            for transform in variants:
                _, crop = transform.augment(photo, mask, Random(42 + idx))
                counts.append(np.count_nonzero(np.asarray(crop) == light))
            rows.append((stem, original, *counts))
    write_table(output / "light_crops.csv", ("id", "native_px", "control_px", "focused_px"), rows)
    print(f"{len(rows)} ảnh có đèn trong mẫu train. Crop còn đèn (thường / ưu tiên): "
          f"{sum(r[2] > 0 for r in rows)} / {sum(r[3] > 0 for r in rows)}.", flush=True)


@torch.inference_mode()
def diagnose(name, metadata, device):
    cfg, model, _ = load_run(name, device)
    # Checkpoint lần đầu lưu đường dẫn Colab. Dùng cùng bộ mask ở mount của phiên hiện tại.
    if os.environ.get("M33_DATA_ROOT"):
        cfg["data"]["data_root"] = os.environ["M33_DATA_ROOT"]
    out = run_dir(name) / "diagnosis"
    loader = loader_for(cfg, "minival", device)
    groups = time_groups(metadata, {stem for stem, _, _ in loader.dataset.samples})
    matrix = np.load(run_dir(name) / "confusion_minival.npy")
    write_table(out / "classes.csv", ("class", "gt_pixels", "pred_pixels", "precision", "recall",
                "most_confused_with", "pixels_to_that_class"), class_table(matrix))
    audit_crops(cfg, out)
    matrices, counts, examples = {}, Counter(), defaultdict(int)
    for images, masks, stems in loader:
        scores = logits_at(model, images.to(device), masks.shape[-2:], cfg["hw"]["precision"])
        preds = scores.argmax(1)
        for i, stem in enumerate(stems):
            target = masks[i].numpy()
            group = groups.get(stem, "unknown")
            current = confusion(preds[i], masks[i].to(device)).cpu().numpy()
            matrices[group] = matrices.get(group, 0) + current
            counts[group] += 1
            prediction = preds[i].cpu().numpy().astype(np.uint8)
            for cls in ("train", "traffic light", "pole"):
                k = CLASS_NAMES.index(cls)
                if examples[cls] >= 2 or current[k].sum() == current[k, k]:
                    continue
                photo, _, _ = loader.dataset.raw(sum(counts.values()) - 1)
                errors = np.full((*target.shape, 3), 90, dtype=np.uint8)
                errors[(target == k) & (prediction != k)] = (240, 48, 48)
                errors[(target != k) & (prediction == k)] = (60, 145, 255)
                errors[target == IGNORE] = 0
                filename = out / f"{cls.replace(' ', '_')}_{stem}.png"
                grid([("Anh goc", photo), ("Ground truth", overlay(np.asarray(photo), target)),
                      ("Du doan", overlay(np.asarray(photo), prediction)),
                      ("Bo sot: do | To thua: xanh | Ignore: den", Image.fromarray(errors))], stem, filename)
                examples[cls] += 1
    if not np.array_equal(sum(matrices.values()), matrix):
        print("Ma trận suy luận lại khác bản lưu. Kiểm tra checkpoint và môi trường tính toán.")
    rows = []
    for group, m in sorted(matrices.items()):
        if m.sum():
            result = summarize(m)
            rows.append((group, counts[group], result["miou"], *result["per_class"].values()))
    write_table(out / "timeofday.csv", ("timeofday", "images", "miou", *CLASS_NAMES), rows)
    print(f"Số ảnh minival theo thời điểm: {dict(counts)}. Kết quả: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--metadata", type=Path, help="JSON thuộc tính ảnh train hoặc ZIP Kaggle")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    diagnose(args.run_name, args.metadata, torch.device(args.device))
