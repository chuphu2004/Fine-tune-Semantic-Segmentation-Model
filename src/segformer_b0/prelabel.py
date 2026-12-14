"""Sinh mask nháp trainId PNG từ best.pt để nhập vào quy trình gán nhãn."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from .constants import IGNORE
from .evaluate import load_run
from .models import logits_at
from .transforms import SegTransform
from .utils import atomic_write


@torch.inference_mode()
def generate(name, paths, output, device, min_confidence):
    cfg, model, _ = load_run(name, device)
    if cfg["pretrained_only"]:
        raise ValueError("Hãy chọn run fine-tune có best.pt.")
    tf = SegTransform(cfg["data"], cfg["hw"])
    for path in paths:
        with Image.open(path) as image:
            photo = image.convert("RGB")
        blank = Image.new("L", photo.size, color=IGNORE)
        values, _ = tf(photo, blank)
        scores = logits_at(model, values[None].to(device), (photo.height, photo.width),
                           cfg["hw"]["precision"])
        if min_confidence is None:
            ids = scores.argmax(dim=1)
        else:
            certainty, ids = scores.softmax(dim=1).max(dim=1)
            ids = ids.masked_fill(certainty < min_confidence, IGNORE)
        mask = Image.fromarray(ids[0].cpu().numpy().astype(np.uint8))
        dest = output / f"{path.stem}_train_id.png"
        atomic_write(dest, lambda temp: mask.save(temp, format="PNG"))
        print(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--images", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-confidence", type=float, help="Pixel dưới ngưỡng được gắn 255 để review")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.min_confidence is not None and not 0 <= args.min_confidence <= 1:
        parser.error("--min-confidence phải thuộc [0, 1]")
    if len({path.stem for path in args.images}) != len(args.images):
        parser.error("Ảnh đầu vào phải có stem khác nhau để tránh trùng tên mask.")
    for path in args.images:
        dest = args.output / f"{path.stem}_train_id.png"
        if dest.exists():
            parser.error(f"Đã có {dest}. Hãy chọn thư mục output mới.")
    generate(args.run_name, args.images, args.output, torch.device(args.device), args.min_confidence)


if __name__ == "__main__":
    main()
