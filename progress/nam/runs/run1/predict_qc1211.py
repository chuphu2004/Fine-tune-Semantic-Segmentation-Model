"""Apply the locked QC1211 inference recipe to new RGB images.

Run inside the prepared SegMAN CUDA environment, from the unpacked QC1211
project directory. Use --help for inputs. No training or label files needed.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from torchvision.io import ImageReadMode, read_image

sys.path.insert(0, str(Path.cwd()))
from src.constants import CLASS_NAMES, PALETTE
from src.evaluate import predict
from src.models import build_model
from src.transforms import build_transforms
from src.utils import load_yaml


def load_for_inference(root, recipe):
    run = recipe["run_name"]
    if run != "segman_s__colab_t4__NAM__bonus_fn1__4h__weighted_qc1211_0449a1a1e2":
        raise ValueError("Unexpected source run")
    cfg = load_yaml(root / "nam/results" / run / "config.yaml")
    checkpoint = root / "checkpoints" / run / "best.pt"
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != recipe["sha256"]:
        raise ValueError("best.pt differs from the checkpoint used for calibration")
    # Only the training loss uses class_weight. Its buffer is nonpersistent.
    model = build_model(dict(cfg["model"], loss="ce"))
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state["iter"] != recipe["iter"] or cfg["run_name"] != run:
        raise ValueError("Run or iteration mismatch")
    model.load_state_dict(state["model"], strict=True)
    return model.cuda().eval(), cfg


@torch.no_grad()
def segment(image, model, cfg, recipe):
    """Return train IDs [H,W] on CPU. Input is an RGB uint8 tensor [3,H,W]."""
    device = next(model.parameters()).device
    if recipe["aggregation"] != "mean logits then add ln(factors)":
        raise ValueError("Unsupported inference method")
    factors = recipe["factors"]
    if set(factors) - set(CLASS_NAMES):
        raise ValueError("Unknown class in inference factors")
    offset = torch.tensor([math.log(factors.get(k, 1.0)) for k in CLASS_NAMES],
                          device=device).view(1, -1, 1, 1)
    size = image.shape[-2:]
    mask = torch.empty(0, dtype=torch.long)
    total = None
    views = recipe["views"]
    for short in sorted({s for s, _ in views}):
        hw = dict(cfg["hw"], eval_short=short)
        transform = build_transforms(dict(cfg, hw=hw))[1]
        x = transform(image, mask)[0].to(device)
        flips = [f for s, f in views if s == short]
        batch = torch.stack([x.flip(-1) if f else x for f in flips])
        logits = predict(model, batch, size, recipe["precision"])
        for flip, z in zip(flips, logits.split(1)):
            z = z.flip(-1) if flip else z
            total = z if total is None else total + z
    return (total / len(views) + offset).argmax(1)[0].byte().cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/content/drive/MyDrive/M33"))
    parser.add_argument("--recipe", required=True, type=Path, help="Path to inference.json")
    parser.add_argument("--out", required=True, type=Path, help="A new output directory")
    parser.add_argument("images", nargs="+", type=Path)
    args = parser.parse_args()
    if len({p.stem for p in args.images}) != len(args.images):
        parser.error("Image stems must be unique")
    recipe = json.loads(args.recipe.read_text(encoding="utf-8"))
    model, cfg = load_for_inference(args.root, recipe)
    args.out.mkdir(parents=True, exist_ok=False)
    palette = np.array(PALETTE, dtype=np.uint8)
    for path in args.images:
        image = read_image(str(path), ImageReadMode.RGB)
        ids = segment(image, model, cfg, recipe)
        Image.fromarray(ids).save(args.out / (path.stem + "_train_id.png"))
        Image.fromarray(palette[ids]).save(args.out / (path.stem + "_color.png"))
        print(path.name, ids.shape, flush=True)


if __name__ == "__main__":
    main()
