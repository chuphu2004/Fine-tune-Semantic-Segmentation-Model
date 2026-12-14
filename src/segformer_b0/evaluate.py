"""Đánh giá checkpoint hoặc baseline zero-shot trên minival/test."""

import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .constants import CLASS_NAMES, NUM_CLASSES
from .datasets import BDDSegDataset
from .metrics import AP_BINS, ap_hist, average_precision, confusion, summarize
from .models import build_model, logits_at, probs_multiscale
from .transforms import SegTransform
from .utils import atomic_write, checkpoint_dir, data_config, load_yaml, run_dir, write_json, write_yaml


def loader_for(cfg, split, device):
    data, hw = cfg["data"], cfg["hw"]
    dataset = BDDSegDataset(data, split, SegTransform(data, hw))
    return DataLoader(
        dataset, batch_size=hw["eval_batch_size"], num_workers=hw["num_workers"],
        pin_memory=device.type == "cuda",
    )


@torch.inference_mode()
def measure(model, loader, precision, device, *, histogram=None, flip=False, scales=None):
    model.eval()
    matrix = torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.int64, device=device)
    for images, masks, _ in loader:
        images, masks = images.to(device, non_blocking=True), masks.to(device, non_blocking=True)
        if scales:
            scores = probs_multiscale(model, images, masks.shape[-2:], precision, scales, flip)
            is_prob = True
        else:
            scores = logits_at(model, images, masks.shape[-2:], precision, flip)
            is_prob = flip
        predictions = scores.argmax(1)
        if histogram is not None:
            histogram += ap_hist(scores if is_prob else scores.softmax(1), masks)
        matrix += confusion(predictions, masks)
    return matrix.cpu().numpy()


def metrics_tag(split, flip=False, scales=None, suffix=None):
    tag = split
    if suffix:
        tag += f"_{suffix}"
    if scales:
        tag += "_ms"
    if flip:
        tag += "_tta"
    return tag


def save_metrics(cfg, split, matrix, count, iteration, *, histogram=None, flip=False, scales=None, suffix=None):
    out = run_dir(cfg["run_name"])
    digest = sha256((Path(cfg["data"]["splits_dir"]) / f"{split}.txt").read_bytes()).hexdigest()
    result = summarize(matrix)
    tag = metrics_tag(split, flip, scales, suffix)
    if histogram is not None:
        ap = average_precision(histogram)
        result["map"] = float(np.nanmean(ap))
        result["per_class_ap"] = {c: float(v) if np.isfinite(v) else None for c, v in zip(CLASS_NAMES, ap)}
        def write_hist(path):
            with path.open("wb") as stream:
                np.save(stream, histogram)
        atomic_write(out / f"ap_hist_{tag}.npy", write_hist)
    result.update(
        n_images=count, eval_res=cfg["data"]["orig_size"], tta=flip,
        scales=list(scales) if scales else [1.0], eval_set=suffix or "bdd100k",
        split_sha256=digest, ckpt="pretrained" if cfg["pretrained_only"] else "best.pt",
        iter=iteration,
    )

    def write_per_class(path):
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["class", "iou", "ap"])
            writer.writerows((name, result["per_class"][name], result.get("per_class_ap", {}).get(name)) for name in CLASS_NAMES)

    def write_matrix(path):
        with path.open("wb") as stream:
            np.save(stream, matrix)

    def write_matrix_csv(path):
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["gt \\ pred", *CLASS_NAMES])
            writer.writerows([name, *map(int, row)] for name, row in zip(CLASS_NAMES, matrix))

    atomic_write(out / f"per_class_{tag}.csv", write_per_class)
    atomic_write(out / f"confusion_{tag}.npy", write_matrix)
    atomic_write(out / f"confusion_{tag}.csv", write_matrix_csv)
    write_json(out / f"metrics_{tag}.json", result)
    print(f"{cfg['run_name']} | {tag}: {count} ảnh, mIoU {result['miou']:.2%}")
    return result


def read_metrics(name, split):
    path = run_dir(name) / f"metrics_{split}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_run(name, device):
    cfg = load_yaml(run_dir(name) / "config.yaml")
    snapshot = None
    if not cfg["pretrained_only"]:
        snapshot = torch.load(checkpoint_dir(name) / "best.pt", map_location="cpu", weights_only=True)
        if snapshot["config"] != cfg:
            raise ValueError(f"best.pt và config.yaml của {name} không khớp.")
    model = build_model(cfg["model"], snapshot).to(device).eval()
    return cfg, model, snapshot["iter"] if snapshot else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name")
    parser.add_argument("--model", help="YAML model cho baseline zero-shot")
    parser.add_argument("--hw", default="configs/hw/colab_free.yaml")
    parser.add_argument("--data", default="configs/data_b0.yaml")
    parser.add_argument("--pretrained-only", action="store_true")
    parser.add_argument("--split", required=True, choices=("minival", "test"))
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--flip-tta", action="store_true")
    parser.add_argument("--scales", type=float, nargs="+",
                        help="Multi-scale TTA, ví dụ: --scales 0.75 1.0 1.25 1.5")
    parser.add_argument("--data-override",
                        help="YAML data dùng thay cho data trong config của run (chấm trên bộ test khác)")
    parser.add_argument("--tag", help="Hậu tố tên file kết quả, ví dụ bn1 -> metrics_test_bn1.json")
    args = parser.parse_args()
    if args.data_override and not args.tag:
        parser.error("--data-override cần --tag để không ghi đè kết quả test BDD100K")
    device = torch.device(args.device)
    if args.pretrained_only:
        if not args.model:
            parser.error("--pretrained-only cần --model")
        model_cfg = load_yaml(args.model)
        name = args.run_name or f"{model_cfg['name']}__zeroshot"
        out = run_dir(name)
        hw_cfg = load_yaml(args.hw)
        hw_cfg.pop("epochs", None)  # Baseline cũ vẫn dùng được khi đổi ngân sách train.
        cfg = {
            "run_name": name, "model": model_cfg, "hw": hw_cfg,
            "data": data_config(args.data), "pretrained_only": True,
        }
        path = out / "config.yaml"
        if path.exists() and cfg != load_yaml(path):
            parser.error(f"Run {name} đã có config khác, hãy dùng tên mới.")
        write_yaml(path, cfg)
    elif args.run_name:
        name = args.run_name
    else:
        parser.error("Cần --run-name hoặc --pretrained-only")
    cfg, model, iteration = load_run(name, device)
    if args.data_override:
        # Đọc YAML trực tiếp, không để biến môi trường M33_DATA_ROOT ghi đè data_root.
        override = load_yaml(args.data_override)
        if override["orig_size"] != cfg["data"]["orig_size"]:
            raise ValueError("orig_size của bộ test mới phải trùng với run.")
        cfg = {**cfg, "data": override}
    scales = sorted(set(args.scales)) if args.scales else None
    if scales == [1.0]:
        scales = None
    loader = loader_for(cfg, args.split, device)
    hist = torch.zeros((NUM_CLASSES, 2, AP_BINS), dtype=torch.long, device=device)
    matrix = measure(model, loader, cfg["hw"]["precision"], device, histogram=hist,
                     flip=args.flip_tta, scales=scales)
    save_metrics(cfg, args.split, matrix, len(loader.dataset), iteration, histogram=hist.cpu().numpy(),
                 flip=args.flip_tta, scales=scales, suffix=args.tag)


if __name__ == "__main__":
    main()
