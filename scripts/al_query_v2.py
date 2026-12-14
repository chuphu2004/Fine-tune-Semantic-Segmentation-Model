"""Pha 2 Active Learning (data_v2):
1. Quét bdd100k_labels_images_train.json (70.000 ảnh 100k/train), loại bỏ tuyệt đối
   mọi ID đã có trong train/minival/test/train_v1.
2. Lọc ảnh có box 2D của các lớp yếu (đặc biệt `train`, `motor`, `rider`, `bike`,
   `traffic light`, `bus`, `traffic sign`) và ưu tiên bối cảnh tối/đêm/mưa.
3. Dùng best.pt của bản v2 chấm điểm uncertainty (entropy + tỉ lệ pixel dưới ngưỡng
   confidence, tập trung trong vùng box lớp yếu) để chọn top K ảnh giá trị nhất.
4. Xuất ảnh gốc, mask nháp `_train_id.png` (gán 255 vùng không chắc chắn), ảnh overlay
   xem trước và `al_candidates.csv` để review/sửa tay.
"""

import argparse
import csv
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import torch

from src.segformer_b0.constants import IGNORE
from src.segformer_b0.datasets import read_ids
from src.segformer_b0.evaluate import load_run
from src.segformer_b0.models import logits_at
from src.segformer_b0.transforms import SegTransform
from src.segformer_b0.utils import atomic_write
from src.segformer_b0.visualize import overlay

WEAK_BOX_CATEGORIES = (
    "train", "motor", "rider", "bike", "truck", "traffic light", "traffic sign", "bus",
)


def scan_candidates(labels_json, images_dir, reserved_ids, *, dark_only=False, day_only=False):
    import ijson

    # Hỗ trợ cả cấu trúc phẳng images/100k/train/*.jpg lẫn thư mục con trainA/trainB của Kaggle.
    img_index = {p.stem: p for p in images_dir.rglob("*.jpg")}
    candidates = []
    with labels_json.open("rb") as stream:
        for entry in ijson.items(stream, "item"):
            stem = Path(entry.get("name", "")).stem
            if not stem or stem in reserved_ids:
                continue
            attrs = entry.get("attributes") or {}
            timeofday = attrs.get("timeofday", "unknown")
            weather = attrs.get("weather", "unknown")
            is_dark = timeofday in ("night", "dawn/dusk")
            if dark_only and not is_dark:
                continue
            if day_only and timeofday != "daytime":
                continue

            boxes = []
            counts = {}
            for lbl in entry.get("labels") or ():
                cat = lbl.get("category")
                if cat in WEAK_BOX_CATEGORIES and "box2d" in lbl:
                    b = lbl["box2d"]
                    x1, y1, x2, y2 = float(b["x1"]), float(b["y1"]), float(b["x2"]), float(b["y2"])
                    # Bỏ box quá nhỏ/xa (< 400 px²) để SAM cắt được vật thể rõ nét.
                    if (x2 - x1) * (y2 - y1) < 400.0:
                        continue
                    boxes.append((cat, x1, y1, x2, y2))
                    counts[cat] = counts.get(cat, 0) + 1
            if not counts:
                continue

            img_path = img_index.get(stem)
            if img_path is None:
                continue

            # Ưu tiên cao nhất cho lớp `train` (hiện 0% IoU), sau đó motor/rider/bike/truck/đèn/biển.
            priority = (
                40.0 * bool(counts.get("train"))
                + 8.0 * bool(counts.get("motor"))
                + 7.0 * bool(counts.get("rider"))
                + 6.0 * bool(counts.get("bike"))
                + 5.0 * bool(counts.get("truck"))
                + 4.0 * bool(counts.get("traffic light"))
                + 3.0 * bool(counts.get("traffic sign"))
                + 3.0 * bool(counts.get("bus"))
            )
            if not day_only:
                if is_dark:
                    priority *= 1.15
                if weather == "rainy":
                    priority *= 1.15
            candidates.append({
                "stem": stem,
                "image_path": img_path,
                "timeofday": timeofday,
                "weather": weather,
                "counts": counts,
                "boxes": boxes,
                "priority": round(priority, 2),
            })
    candidates.sort(key=lambda item: (-item["priority"], item["stem"]))
    return candidates


@torch.inference_mode()
def score_pool(candidates, run_name, device_name, min_confidence, pool_limit):
    device = torch.device(device_name)
    cfg, model, _ = load_run(run_name, device)
    tf = SegTransform(cfg["data"], cfg["hw"])
    pool = candidates[:pool_limit] if pool_limit > 0 else candidates

    scored = []
    for idx, item in enumerate(pool, 1):
        with Image.open(item["image_path"]) as img:
            photo = img.convert("RGB")
        blank = Image.new("L", photo.size, color=IGNORE)
        values, _ = tf(photo, blank)
        logits = logits_at(model, values[None].to(device), (photo.height, photo.width), cfg["hw"]["precision"])
        probs = logits.softmax(dim=1)[0]
        conf, pred = probs.max(dim=0)

        # Tính độ bất định toàn ảnh và độ bất định riêng trong các bounding box lớp yếu.
        uncertain_global = float((conf < min_confidence).float().mean().item())
        entropy = float((-(probs.clamp_min(1e-6) * probs.clamp_min(1e-6).log()).sum(dim=0)).mean().item())
        box_mask = torch.zeros((photo.height, photo.width), dtype=torch.bool, device=device)
        for _, x1, y1, x2, y2 in item["boxes"]:
            x1i, y1i = max(0, int(x1)), max(0, int(y1))
            x2i, y2i = min(photo.width, int(x2) + 1), min(photo.height, int(y2) + 1)
            if x2i > x1i and y2i > y1i:
                box_mask[y1i:y2i, x1i:x2i] = True
        uncertain_box = float((conf[box_mask] < min_confidence).float().mean().item()) if box_mask.any() else uncertain_global

        ids = pred.masked_fill(conf < min_confidence, IGNORE).cpu().numpy().astype(np.uint8)
        al_score = item["priority"] * (1.0 + 2.5 * uncertain_box + 1.5 * uncertain_global + 0.5 * entropy)
        scored.append({
            **item,
            "uncertain_box": round(uncertain_box, 4),
            "uncertain_global": round(uncertain_global, 4),
            "entropy": round(entropy, 4),
            "al_score": round(al_score, 3),
            "pred_mask": ids,
        })
        if idx % 100 == 0 or idx == len(pool):
            print(f"[AL query] Đã chấm uncertainty {idx}/{len(pool)} ảnh", flush=True)

    scored.sort(key=lambda item: (-item["al_score"], item["stem"]))
    return scored


def select_balanced(scored, top_k, min_train_quota):
    """Đảm bảo giữ tối đa ảnh có `train` (tối thiểu `min_train_quota` nếu đủ) + các ảnh điểm cao nhất."""
    train_items = [item for item in scored if item["counts"].get("train")]
    chosen = train_items[:min(min_train_quota, top_k)]
    chosen_stems = {item["stem"] for item in chosen}
    for item in scored:
        if len(chosen) >= top_k:
            break
        if item["stem"] not in chosen_stems:
            chosen.append(item)
            chosen_stems.add(item["stem"])
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels-json", type=Path, required=True, help="Đường dẫn bdd100k_labels_images_train.json")
    parser.add_argument("--images-dir", type=Path, required=True, help="Thư mục bdd100k/images/100k/train")
    parser.add_argument("--splits-dir", type=Path, default=Path("splits"))
    parser.add_argument("--run-name", help="Tên run có best.pt để chấm uncertainty + pre-label (tùy chọn)")
    parser.add_argument("--min-confidence", type=float, default=0.70)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--dark-only", action="store_true", help="Chỉ lọc ảnh night hoặc dawn/dusk")
    parser.add_argument("--day-only", action="store_true", help="Chỉ lọc ảnh ban ngày (daytime) để pre-label nền sạch")
    parser.add_argument("--max-uncertain-global", type=float, default=1.0, help="Loại ảnh có tỉ lệ pixel nền 255 vượt ngưỡng (vd. 0.25)")
    parser.add_argument("--pool-limit", type=int, default=600, help="Số ảnh ứng viên đưa qua model chấm điểm")
    parser.add_argument("--top-k", type=int, default=150, help="Số ảnh chọn cho vòng Active Learning")
    parser.add_argument("--train-quota", type=int, default=50, help="Số ảnh có box `train` ưu tiên giữ lại")
    parser.add_argument("--output", type=Path, default=Path("external_data/al_round1"))
    args = parser.parse_args()

    reserved = set()
    for split in ("train", "minival", "test"):
        reserved.update(read_ids(args.splits_dir, split))
    if (args.splits_dir / "train_v1.txt").is_file():
        reserved.update(read_ids(args.splits_dir, "train_v1"))

    candidates = scan_candidates(
        args.labels_json, args.images_dir, reserved,
        dark_only=args.dark_only, day_only=args.day_only,
    )
    n_train = sum(1 for c in candidates if c["counts"].get("train"))
    n_dark = sum(1 for c in candidates if c["timeofday"] in ("night", "dawn/dusk"))
    n_rain = sum(1 for c in candidates if c["weather"] == "rainy")
    print(f"Tìm thấy {len(candidates)} ứng viên 100K (không trùng split): "
          f"có train={n_train}, tối/đêm={n_dark}, mưa={n_rain}.", flush=True)
    if not candidates:
        return

    if args.run_name:
        scored = score_pool(candidates, args.run_name, args.device, args.min_confidence, args.pool_limit)
        if args.max_uncertain_global < 1.0:
            before = len(scored)
            scored = [item for item in scored if item["uncertain_global"] <= args.max_uncertain_global]
            print(f"Lọc nền sạch (uncertain_global <= {args.max_uncertain_global:.2f}): giữ {len(scored)}/{before} ảnh.", flush=True)
    else:
        scored = [
            {**item, "uncertain_box": None, "uncertain_global": None, "entropy": None,
             "al_score": item["priority"], "pred_mask": None}
            for item in candidates
        ]

    chosen = select_balanced(scored, args.top_k, args.train_quota)
    args.output.mkdir(parents=True, exist_ok=True)
    img_out = args.output / "images"
    img_out.mkdir(parents=True, exist_ok=True)
    mask_out = args.output / "prelabels_train_id"
    vis_out = args.output / "prelabels_overlay"
    if args.run_name:
        mask_out.mkdir(parents=True, exist_ok=True)
        vis_out.mkdir(parents=True, exist_ok=True)

    rows = []
    for item in chosen:
        shutil.copy2(item["image_path"], img_out / f"{item['stem']}.jpg")
        if item["pred_mask"] is not None:
            dest_mask = mask_out / f"{item['stem']}_train_id.png"
            atomic_write(dest_mask, lambda p: Image.fromarray(item["pred_mask"], mode="L").save(p, format="PNG"))
            with Image.open(item["image_path"]) as src:
                rgb = np.asarray(src.convert("RGB"))
            overlay(rgb, item["pred_mask"]).resize((640, 360)).save(vis_out / f"{item['stem']}_overlay.png")
        rows.append([
            item["stem"], item["timeofday"], item["weather"],
            json.dumps(item["counts"], ensure_ascii=False),
            item["priority"], item["uncertain_box"], item["uncertain_global"],
            item["entropy"], item["al_score"],
        ])

    csv_path = args.output / "al_candidates.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "stem", "timeofday", "weather", "boxes", "priority",
            "uncertain_box", "uncertain_global", "entropy", "al_score",
        ])
        writer.writerows(rows)

    chosen_train = sum(1 for item in chosen if item["counts"].get("train"))
    print(f"Đã xuất {len(chosen)} ảnh Active Learning (có box `train`: {chosen_train}) tại {args.output}", flush=True)


if __name__ == "__main__":
    main()
