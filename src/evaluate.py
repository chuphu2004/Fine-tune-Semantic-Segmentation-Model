"""Evaluate a run's best.pt (or a pretrained model zero-shot) on minival / test (pipeline.md §7).

python -m src.evaluate --run-name <run> --split minival|test [--tta]
python -m src.evaluate --model configs/models/segformer_b1.yaml --pretrained-only --split test
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .constants import CLASS_NAMES
from .datasets import make_dataset
from .metrics import ap_hist, confusion, summarize
from .models import build_model
from .transforms import build_transforms
from .utils import ROOT, autocast, build_config, ckpt_dir, dump_yaml, load_yaml, resolve, run_dir, write_env


def load_run(run_name, ckpt_root=None):
    """-> (cfg, model on GPU in eval mode, info about the weights used).
    ckpt_root overrides the run's own hw.ckpt_root (e.g. a teammate's Colab run whose best.pt was downloaded)."""
    cfg = load_yaml(ROOT / "results" / run_name / "config.yaml")
    model = build_model(cfg["model"])
    info = {"ckpt": "pretrained", "iter": 0}
    if not cfg.get("pretrained_only"):
        d = resolve(ckpt_root) / run_name if ckpt_root else ckpt_dir(cfg)
        best = torch.load(d / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(best["model"])
        info = {"ckpt": "best.pt", "iter": best["iter"]}
    return cfg, model.cuda().eval(), info


@torch.no_grad()
def predict(model, images, out_size, precision, tta=False):
    """Class scores upsampled (bilinear) to out_size. With tta: mean softmax of image + h-flip."""
    with autocast(precision):
        out = model.predict_logits(images)
        if tta:
            out = out.softmax(1) + model.predict_logits(images.flip(-1)).flip(-1).softmax(1)
    return F.interpolate(out.float(), size=tuple(out_size), mode="bilinear", align_corners=False)


@torch.no_grad()
def run_eval(model, loader, precision, tta=False, ap=False):
    """-> confusion (numpy); with ap=True -> (confusion, ap_hist) for pixel-level mAP."""
    model.eval()
    conf = hist = None
    for images, masks, _ in loader:
        images, masks = images.cuda(non_blocking=True), masks.cuda(non_blocking=True)
        out = predict(model, images, masks.shape[-2:], precision, tta)
        c = confusion(out.argmax(1), masks)
        conf = c if conf is None else conf + c
        if ap:  # predict returns logits, or the sum of 2 softmaxes with tta
            h = ap_hist(out / 2 if tta else out.softmax(1), masks)
            hist = h if hist is None else hist + h
    return (conf.cpu().numpy(), hist.cpu().numpy()) if ap else conf.cpu().numpy()


def save_metrics(out, tag, conf, hist=None, **extra):
    """results/<run>/metrics_<tag>.json, per_class_<tag>.csv, confusion_<tag>.npy (pipeline.md §7),
    + ap_hist_<tag>.npy when hist is given (PR curves / mAP)."""
    res = summarize(conf, hist)
    res.update(extra)
    (out / f"metrics_{tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    ap = res.get("per_class_ap", {})
    with open(out / f"per_class_{tag}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class", "iou", "acc", "ap"])
        w.writerows([n, res["per_class"][n], res["per_class_acc"][n], ap.get(n, "")] for n in CLASS_NAMES)
    np.save(out / f"confusion_{tag}.npy", conf)
    if hist is not None:
        np.save(out / f"ap_hist_{tag}.npy", hist)
    return res


def eval_loader(cfg, split):
    ds = make_dataset(cfg["data"], split, build_transforms(cfg)[1])
    nw = cfg["hw"]["num_workers"]
    return DataLoader(ds, batch_size=cfg["hw"]["batch_size"], num_workers=nw, pin_memory=True,
                      persistent_workers=nw > 0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name")
    ap.add_argument("--model", help="with --pretrained-only")
    ap.add_argument("--hw", default="configs/hw/gpu_12g.yaml", help="with --pretrained-only")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides with --pretrained-only")
    ap.add_argument("--pretrained-only", action="store_true")
    ap.add_argument("--split", required=True, choices=["minival", "test"])
    ap.add_argument("--tta", action="store_true")
    a = ap.parse_args(argv)
    if a.pretrained_only:
        assert a.model, "--pretrained-only needs --model"
        name = a.run_name or f"{Path(a.model).stem}__zeroshot"
        cfg = build_config(a.model, a.hw, name, a.set)
        cfg["pretrained_only"] = True
        dump_yaml(cfg, run_dir(name) / "config.yaml")
        write_env(run_dir(name) / "env.txt")
        a.run_name = name
    assert a.run_name, "need --run-name or --pretrained-only"
    if a.split == "test":
        print("NOTE: test split = final report only; never use it to pick checkpoints or hyperparameters.")
    cfg, model, info = load_run(a.run_name)
    loader = eval_loader(cfg, a.split)
    conf, hist = run_eval(model, loader, cfg["hw"]["precision"], a.tta, ap=True)
    tag = a.split + ("_tta" if a.tta else "")
    res = save_metrics(run_dir(a.run_name), tag, conf, hist, n_images=len(loader.dataset),
                       eval_res=cfg["data"]["orig_size"], tta=a.tta, **info)
    print(f"{a.run_name} {tag}: mIoU {res['miou']:.4f} mAP {res['map']:.4f} pixel_acc {res['pixel_acc']:.4f} "
          f"macc {res['macc']:.4f} ({res['n_images']} images, {info['ckpt']} iter {info['iter']})")
    for n in CLASS_NAMES:
        v = res["per_class"][n]
        print(f"  {n:14s} {'nan' if v is None else f'{v:.4f}'}")


if __name__ == "__main__":
    main()
