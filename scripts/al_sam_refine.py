"""Dùng SAM (facebook/sam-vit-base) cắt mask sắc nét từ bounding box 2D của BDD100K 100K
để hoàn thiện mask nháp Active Learning (`al_round1`) và xuất gói `external_v2` + `train_v2.txt`.
"""

import argparse
import csv
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image, ImageDraw
import torch

from src.segformer_b0.constants import CLASS_NAMES, IGNORE, NUM_CLASSES
from src.segformer_b0.datasets import read_ids
from src.segformer_b0.utils import atomic_write
from src.segformer_b0.visualize import grid, overlay

TARGET_W, TARGET_H = 1280, 720

# Ánh xạ tên box BDD100K -> trainId Cityscapes (vẽ từ lớp lớn trước, lớp nhỏ/hiếm đè sau).
BOX_CAT_ORDER = (
    ("truck", CLASS_NAMES.index("truck")),
    ("bus", CLASS_NAMES.index("bus")),
    ("train", CLASS_NAMES.index("train")),
    ("motor", CLASS_NAMES.index("motorcycle")),
    ("bike", CLASS_NAMES.index("bicycle")),
    ("rider", CLASS_NAMES.index("rider")),
)
BOX_CAT_SET = {name for name, _ in BOX_CAT_ORDER}


def load_boxes_for_stems(labels_json, stems):
    import ijson

    stem_set = set(stems)
    found = {}
    with labels_json.open("rb") as stream:
        for entry in ijson.items(stream, "item"):
            stem = Path(entry.get("name", "")).stem
            if stem not in stem_set:
                continue
            by_cat = {}
            for lbl in entry.get("labels") or ():
                cat = lbl.get("category")
                if cat in BOX_CAT_SET and "box2d" in lbl:
                    b = lbl["box2d"]
                    by_cat.setdefault(cat, []).append([
                        float(b["x1"]), float(b["y1"]), float(b["x2"]), float(b["y2"]),
                    ])
            found[stem] = by_cat
            if len(found) == len(stem_set):
                break
    return found


def draw_boxes(photo, boxes_by_cat):
    canvas = photo.copy()
    draw = ImageDraw.Draw(canvas)
    for cat, boxes in boxes_by_cat.items():
        color = (255, 60, 60) if cat == "train" else (255, 210, 40)
        for x1, y1, x2, y2 in boxes:
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
            draw.text((x1 + 4, max(0, y1 - 12)), cat, fill=color)
    return canvas


@torch.inference_mode()
def refine_with_sam(al_dir, labels_json, out_dir, *, sam_id="facebook/sam-vit-base",
                    device_name="cuda", splits_dir=Path("splits"), write_split=None,
                    exclude_ids=(), max_panels=24, min_sam_iou=0.72, hood_y=645):
    from transformers import SamModel, SamProcessor

    device = torch.device(device_name)
    processor = SamProcessor.from_pretrained(sam_id)
    model = SamModel.from_pretrained(sam_id).to(device).eval()

    with (al_dir / "al_candidates.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    excluded = set(exclude_ids)
    stems = [row["stem"] for row in rows if row["stem"] not in excluded]
    boxes_map = load_boxes_for_stems(labels_json, stems)

    img_out = out_dir / "images" / "train"
    lbl_out = out_dir / "labels" / "train"
    panel_out = out_dir / "review_panels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)
    panel_out.mkdir(parents=True, exist_ok=True)

    kept_stems = []
    sam_pixel_counts = {cat: 0 for cat, _ in BOX_CAT_ORDER}
    panels_saved = 0

    for idx, stem in enumerate(stems, 1):
        img_path = al_dir / "images" / f"{stem}.jpg"
        pre_path = al_dir / "prelabels_train_id" / f"{stem}_train_id.png"
        if not img_path.is_file() or not pre_path.is_file():
            raise FileNotFoundError(f"Thiếu ảnh hoặc prelabel cho {stem} trong {al_dir}")

        with Image.open(img_path) as src:
            photo = src.convert("RGB")
            if photo.size != (TARGET_W, TARGET_H):
                raise ValueError(f"Ảnh {img_path} sai kích thước {photo.size}")
        with Image.open(pre_path) as msrc:
            base_mask = np.array(msrc, dtype=np.uint8)
        refined = base_mask.copy()

        by_cat = boxes_map.get(stem, {})
        all_boxes = []
        box_tids = []
        box_cats = []
        for cat, tid in BOX_CAT_ORDER:
            for box in by_cat.get(cat, ()):
                all_boxes.append(box)
                box_tids.append(tid)
                box_cats.append(cat)

        if all_boxes:
            inputs = processor(photo, input_boxes=[all_boxes], return_tensors="pt").to(device)
            outputs = model(**inputs)
            masks = processor.image_processor.post_process_masks(
                outputs.pred_masks.cpu(),
                inputs["original_sizes"].cpu(),
                inputs["reshaped_input_sizes"].cpu(),
            )[0]  # (N_boxes, 3, H, W)
            iou_scores = outputs.iou_scores[0].cpu().numpy()
            best_idx = iou_scores.argmax(axis=-1)
            for b_i, (box, tid, cat) in enumerate(zip(all_boxes, box_tids, box_cats)):
                score = float(iou_scores[b_i, int(best_idx[b_i])])
                if score < min_sam_iou:
                    continue
                x1, y1, x2, y2 = [int(round(v)) for v in box]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(TARGET_W, x2), min(TARGET_H, y2)
                if x2 <= x1 or y2 <= y1:
                    continue
                # Ép mask SAM nằm gọn trong bounding box 2D để không bao giờ tràn ra nền hoặc nắp ca-pô.
                seg = masks[b_i, int(best_idx[b_i])].numpy() > 0
                clipped = np.zeros_like(seg)
                clipped[y1:y2, x1:x2] = seg[y1:y2, x1:x2]
                # Nếu box quá sát mép dưới (dải nắp ca-pô) và không phải xe/tàu chiếm khung lớn hợp lệ, tránh tô đè dải đáy.
                box_area = (x2 - x1) * (y2 - y1)
                fill_ratio = float(clipped.sum()) / max(1, box_area)
                if 0.05 <= fill_ratio <= 0.96:
                    refined[clipped] = tid
                    sam_pixel_counts[cat] += int(clipped.sum())

        # Dải đáy ảnh (nắp ca-pô xe quay): nếu không nằm trong box lớp SAM nào vừa cắt mà bị prelabel gán thành xe/đường không chắc,
        # giữ nguyên 255 ở vùng dưới hood_y nếu là nhãn phương tiện (car/truck/bus) không có trong box.
        if hood_y < TARGET_H:
            vehicle_ids = (
                CLASS_NAMES.index("car"),
                CLASS_NAMES.index("truck"),
                CLASS_NAMES.index("bus"),
            )
            bottom_mask = refined[hood_y:, :]
            sam_changed = refined[hood_y:, :] != base_mask[hood_y:, :]
            for vid in vehicle_ids:
                bottom_mask[(bottom_mask == vid) & (~sam_changed)] = IGNORE

        if np.any((refined >= NUM_CLASSES) & (refined != IGNORE)):
            raise ValueError(f"Mask sau SAM có giá trị lỗi ở {stem}")

        shutil.copy2(img_path, img_out / f"{stem}.jpg")
        dest_mask = lbl_out / f"{stem}_train_id.png"
        atomic_write(dest_mask, lambda p: Image.fromarray(refined, mode="L").save(p, format="PNG"))
        kept_stems.append(stem)

        # Lưu ảnh đối chiếu (ưu tiên các ảnh có `train`) để người dùng kiểm tra nhanh.
        if panels_saved < max_panels and ("train" in by_cat or panels_saved < 6):
            rgb = np.asarray(photo)
            grid(
                [
                    ("Anh goc + 2D Box", draw_boxes(photo, by_cat)),
                    ("Pre-label v2 (255 = bo qua)", overlay(rgb, base_mask)),
                    ("Sau SAM box-prompt", overlay(rgb, refined)),
                    ("Chi lop SAM moi", overlay(np.zeros_like(rgb), np.where(refined != base_mask, refined, IGNORE))),
                ],
                stem,
                panel_out / f"review_{stem}.png",
            )
            panels_saved += 1

        if idx % 25 == 0 or idx == len(stems):
            print(f"[SAM refine] {idx}/{len(stems)} ảnh", flush=True)

    print("Tổng pixel SAM cắt theo lớp:", json.dumps(sam_pixel_counts, ensure_ascii=False), flush=True)
    if write_split:
        base_split = "train_v1" if (splits_dir / "train_v1.txt").is_file() else "train"
        base_ids = read_ids(splits_dir, base_split)
        reserved = set(base_ids) | set(read_ids(splits_dir, "minival")) | set(read_ids(splits_dir, "test"))
        overlap = reserved & set(kept_stems)
        if overlap:
            raise ValueError(f"ID mới trùng split hiện có: {sorted(overlap)[:5]}")
        write_split.parent.mkdir(parents=True, exist_ok=True)
        write_split.write_text("\n".join([*base_ids, *kept_stems]) + "\n", encoding="utf-8")
        print(f"Đã ghi {write_split} ({len(base_ids)} cũ + {len(kept_stems)} SAM AL = {len(base_ids) + len(kept_stems)} ảnh)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--al-dir", type=Path, required=True, help="Thư mục al_round1 chứa images/, prelabels_train_id/, al_candidates.csv")
    parser.add_argument("--labels-json", type=Path, required=True, help="Đường dẫn bdd100k_labels_images_train.json")
    parser.add_argument("--output", type=Path, default=Path("external_data/external_v2"))
    parser.add_argument("--sam-id", default="facebook/sam-vit-base")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--splits-dir", type=Path, default=Path("splits"))
    parser.add_argument("--write-split", type=Path, help="Ghi split train mới (vd. /kaggle/working/train_v2.txt)")
    parser.add_argument("--exclude", nargs="*", default=[], help="Danh sách stem muốn loại bỏ sau khi review")
    parser.add_argument("--min-sam-iou", type=float, default=0.72, help="Bỏ mask SAM có iou_score thấp dưới ngưỡng")
    parser.add_argument("--hood-y", type=int, default=645, help="Tọa độ y dải nắp ca-pô ở đáy ảnh để tránh prelabel đoán nhầm phương tiện")
    parser.add_argument("--max-panels", type=int, default=24)
    args = parser.parse_args()
    refine_with_sam(
        args.al_dir, args.labels_json, args.output,
        sam_id=args.sam_id, device_name=args.device,
        splits_dir=args.splits_dir, write_split=args.write_split,
        exclude_ids=args.exclude, max_panels=args.max_panels,
        min_sam_iou=args.min_sam_iou, hood_y=args.hood_y,
    )


if __name__ == "__main__":
    main()
