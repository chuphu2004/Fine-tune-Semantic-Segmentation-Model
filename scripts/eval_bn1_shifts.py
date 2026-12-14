"""Đo mIoU, mAP và IoU từng lớp tách riêng theo 3 ca (sang / chieu / toi) trên m33-data-bn-fn1/test.

Ví dụ:
    python -m scripts.eval_bn1_shifts \
        --run-name segformer_b0__kaggle_vanh_v5_ema_rare720_e26_b4_a2__adapt_lovasz_e4 \
        --bn1-root /kaggle/input/m33-data-bn-fn1/data_bn_fn1 \
        --flip-tta --output /kaggle/working/m33/shifts_report
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.segformer_b0.constants import CLASS_NAMES, NUM_CLASSES
from src.segformer_b0.datasets import BDDSegDataset
from src.segformer_b0.evaluate import load_run
from src.segformer_b0.metrics import AP_BINS, ap_hist, average_precision, confusion, summarize
from src.segformer_b0.models import logits_at, probs_multiscale
from src.segformer_b0.transforms import SegTransform

SHIFTS = ("sang", "chieu", "toi")
WEAK_CLASSES = ("wall", "fence", "pole", "terrain", "rider", "truck", "train", "motorcycle", "bicycle")


def load_shift_map(meta_csv):
    """Đọc cột image_id -> time_group (sang / chieu / toi) từ metadata_train_val.csv."""
    mapping = {}
    with Path(meta_csv).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            img_id = (row.get("image_id") or "").strip()
            group = (row.get("time_group") or "").strip()
            if img_id and group:
                mapping[img_id] = group
    return mapping


def build_bn1_test_cfg(bn1_root, orig_size, mean, std, work_dir):
    root = Path(bn1_root)
    img_dir = root / "test" / "images"
    lbl_dir = root / "test" / "label"
    if not img_dir.is_dir() or not lbl_dir.is_dir():
        raise FileNotFoundError(f"Không thấy test/images hoặc test/label trong {root}")

    stage = Path(work_dir) / "_bn1_shift_stage"
    for link, target in ((stage / "images" / "val", img_dir), (stage / "labels" / "val", lbl_dir)):
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(target.resolve(), target_is_directory=True)
    splits = stage / "splits"
    splits.mkdir(parents=True, exist_ok=True)
    ids = sorted(p.stem for p in img_dir.glob("*.jpg"))
    (splits / "test.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    return {
        "data_root": str(stage),
        "img_dir": "images",
        "mask_dir": "labels",
        "mask_suffix": "_train_id.png",
        "splits_dir": str(splits),
        "orig_size": orig_size,
        "mean": mean,
        "std": std,
    }


@torch.inference_mode()
def evaluate_by_shift(model, loader, shift_map, precision, device, *, flip=False, scales=None):
    model.eval()
    groups = (*SHIFTS, "all")
    matrices = {g: torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.int64, device=device) for g in groups}
    hists = {g: torch.zeros((NUM_CLASSES, 2, AP_BINS), dtype=torch.long, device=device) for g in groups}
    counts = {g: 0 for g in groups}

    for images, masks, stems in loader:
        images, masks = images.to(device, non_blocking=True), masks.to(device, non_blocking=True)
        if scales:
            scores = probs_multiscale(model, images, masks.shape[-2:], precision, scales, flip)
            probs = scores
        else:
            scores = logits_at(model, images, masks.shape[-2:], precision, flip)
            probs = scores if flip else scores.softmax(1)
        preds = scores.argmax(1)

        for i, stem in enumerate(stems):
            g = shift_map.get(stem, "unknown")
            p_i, m_i, pr_i = preds[i : i + 1], masks[i : i + 1], probs[i : i + 1]
            c_mat = confusion(p_i, m_i)
            c_hist = ap_hist(pr_i, m_i)
            matrices["all"] += c_mat
            hists["all"] += c_hist
            counts["all"] += 1
            if g in matrices:
                matrices[g] += c_mat
                hists[g] += c_hist
                counts[g] += 1

    results = {}
    for g in groups:
        mat = matrices[g].cpu().numpy()
        res = summarize(mat)
        ap = average_precision(hists[g].cpu().numpy())
        res["map"] = float(np.nanmean(ap))
        res["n_images"] = counts[g]
        res["per_class_ap"] = {c: float(v) if np.isfinite(v) else None for c, v in zip(CLASS_NAMES, ap)}
        results[g] = (res, mat)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--bn1-root", required=True, help="Thư mục data_bn_fn1 chứa test/ và metadata_train_val.csv")
    parser.add_argument("--flip-tta", action="store_true")
    parser.add_argument("--scales", type=float, nargs="+", help="Multi-scale TTA, ví dụ: 0.75 1.0 1.25 1.5")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    bn1_root = Path(args.bn1_root)
    meta_csv = bn1_root / "metadata_train_val.csv"
    if not meta_csv.is_file():
        raise FileNotFoundError(f"Không thấy metadata_train_val.csv trong {bn1_root}")
    shift_map = load_shift_map(meta_csv)

    cfg, model, iteration = load_run(args.run_name, device)
    test_cfg = build_bn1_test_cfg(
        bn1_root, cfg["data"]["orig_size"], cfg["data"]["mean"], cfg["data"]["std"], out
    )
    dataset = BDDSegDataset(test_cfg, "test", SegTransform(test_cfg, cfg["hw"]))
    loader = DataLoader(
        dataset, batch_size=cfg["hw"]["eval_batch_size"], num_workers=cfg["hw"]["num_workers"],
        pin_memory=device.type == "cuda",
    )

    scales = sorted(set(args.scales)) if args.scales else None
    if scales == [1.0]:
        scales = None
    tag = "bn1_shifts" + ("_ms" if scales else "") + ("_tta" if args.flip_tta else "")

    results = evaluate_by_shift(model, loader, shift_map, cfg["hw"]["precision"], device,
                                flip=args.flip_tta, scales=scales)

    summary_json = {
        "run_name": args.run_name,
        "iter": iteration,
        "flip_tta": args.flip_tta,
        "scales": scales or [1.0],
        "groups": {g: results[g][0] for g in (*SHIFTS, "all")},
    }
    (out / f"{tag}.json").write_text(json.dumps(summary_json, ensure_ascii=False, indent=2), encoding="utf-8")

    with (out / f"{tag}_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["group", "n_images", "miou", "map", "pixel_acc", "macc"])
        for g in (*SHIFTS, "all"):
            r = results[g][0]
            writer.writerow([g, r["n_images"], r["miou"], r["map"], r["pixel_acc"], r["macc"]])

    with (out / f"{tag}_per_class.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["class", *SHIFTS, "all"])
        for cls in CLASS_NAMES:
            writer.writerow([cls, *(results[g][0]["per_class"].get(cls) for g in (*SHIFTS, "all"))])

    lines = [
        f"# Đánh giá theo từng ca (`sang` / `chieu` / `toi`) · `{args.run_name}` (`{tag}`)",
        "",
        "| Ca | Số ảnh | mIoU | mAP | Pixel Acc | mAcc |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for g in (*SHIFTS, "all"):
        r = results[g][0]
        lines.append(f"| `{g}` | {r['n_images']} | **{r['miou']:.2%}** | {r['map']:.2%} | {r['pixel_acc']:.2%} | {r['macc']:.2%} |")

    lines += ["", "## IoU 19 lớp theo từng ca", "", "| Lớp | `sang` | `chieu` | `toi` | `all` |", "|---|---:|---:|---:|---:|"]
    for cls in CLASS_NAMES:
        vals = []
        for g in (*SHIFTS, "all"):
            v = results[g][0]["per_class"].get(cls)
            vals.append(f"{v:.2%}" if v is not None else "—")
        lines.append(f"| `{cls}` | " + " | ".join(vals) + " |")

    md = "\n".join(lines) + "\n"
    (out / f"{tag}.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"Đã lưu báo cáo 3 ca vào {out}")


if __name__ == "__main__":
    main()
