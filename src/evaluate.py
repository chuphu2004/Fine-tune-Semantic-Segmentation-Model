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
from .metrics import confusion, summarize
from .models import build_model, logits_at
from .transforms import SegTransform
from .utils import (
    atomic_write, checkpoint_dir, data_config, load_yaml, run_dir, with_data_root, write_json, write_yaml,
)


def loader_for(cfg, split, device):
    data, hw = cfg["data"], cfg["hw"]
    dataset = BDDSegDataset(data, split, SegTransform(data, hw))
    return DataLoader(
        dataset, batch_size=hw["eval_batch_size"], num_workers=hw["num_workers"],
        pin_memory=device.type == "cuda",
    )


@torch.inference_mode()
def measure(model, loader, precision, device):
    model.eval()
    matrix = torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.int64, device=device)
    for images, masks, _ in loader:
        images, masks = images.to(device, non_blocking=True), masks.to(device, non_blocking=True)
        predictions = logits_at(model, images, masks.shape[-2:], precision).argmax(1)
        matrix += confusion(predictions, masks)
    return matrix.cpu().numpy()


def save_metrics(cfg, split, matrix, count, iteration):
    out = run_dir(cfg["run_name"])
    digest = sha256((Path(cfg["data"]["splits_dir"]) / f"{split}.txt").read_bytes()).hexdigest()
    result = summarize(matrix)
    result.update(
        n_images=count, eval_res=cfg["data"]["orig_size"], tta=False,
        split_sha256=digest, ckpt="pretrained" if cfg["pretrained_only"] else "best.pt",
        iter=iteration,
    )

    def write_per_class(path):
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["class", "iou"])
            writer.writerows((name, result["per_class"][name]) for name in CLASS_NAMES)

    def write_matrix(path):
        with path.open("wb") as stream:
            np.save(stream, matrix)

    atomic_write(out / f"per_class_{split}.csv", write_per_class)
    atomic_write(out / f"confusion_{split}.npy", write_matrix)
    write_json(out / f"metrics_{split}.json", result)
    print(f"{cfg['run_name']} | {split}: {count} ảnh, mIoU {result['miou']:.2%}")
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
    # Kiểm tra checkpoint trước, sau đó mới đổi đường dẫn ảnh/mask cho máy hiện tại.
    cfg["data"] = with_data_root(cfg["data"])
    model = build_model(cfg["model"], snapshot).to(device).eval()
    return cfg, model, snapshot["iter"] if snapshot else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name")
    parser.add_argument("--model", help="YAML model cho baseline zero-shot")
    parser.add_argument("--hw", default="configs/hw/colab_free.yaml")
    parser.add_argument("--data", default="configs/data.yaml")
    parser.add_argument("--pretrained-only", action="store_true")
    parser.add_argument("--split", required=True, choices=("minival", "test"))
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    args = parser.parse_args()
    device = torch.device(args.device)
    if args.pretrained_only:
        if not args.model:
            parser.error("--pretrained-only cần --model")
        model_cfg = load_yaml(args.model)
        name = args.run_name or f"{model_cfg['name']}__zeroshot"
        out = run_dir(name)
        cfg = {
            "run_name": name, "model": model_cfg, "hw": load_yaml(args.hw),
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
    loader = loader_for(cfg, args.split, device)
    matrix = measure(model, loader, cfg["hw"]["precision"], device)
    save_metrics(cfg, args.split, matrix, len(loader.dataset), iteration)


if __name__ == "__main__":
    main()
