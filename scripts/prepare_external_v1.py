"""Lọc, chuẩn hóa 1280×720 + 19 trainId và đóng gói dữ liệu ngoài cho data_v1.

Hỗ trợ các nguồn:
  - ACDC (night, rain): sẵn 19 trainId Cityscapes, 1920×1080 (16:9).
  - NightCity / NightCity+: sẵn 19 trainId Cityscapes, 1024×512 (2:1).
  - Mapillary Vistas (v1.2 / v2.0): tự đọc config*.json để map về 19 trainId.
  - MUSES (night + rain): sẵn 19 trainId Cityscapes, 1920×1080 (16:9).

Chỉ tuyển chọn ảnh có chứa lớp yếu mục tiêu (Tier 1 / Tier 2) vượt ngưỡng pixel,
nhưng vẫn giữ đủ nhãn 19 lớp trên mask của ảnh được chọn.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import re
from time import monotonic
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image

from src.segformer_b0.constants import CLASS_NAMES, IGNORE, NUM_CLASSES
from src.segformer_b0.datasets import read_ids

TARGET_W, TARGET_H = 1280, 720
TARGET_RATIO = TARGET_W / TARGET_H

# Phân tầng lớp yếu theo biểu đồ Pilot M33 và diagnosis/classes.csv.
TIER1_NAMES = ("train", "traffic light", "rider", "motorcycle", "bicycle", "pole")
TIER2_NAMES = ("wall", "bus", "traffic sign", "fence", "terrain")
TIER1_IDS = tuple(CLASS_NAMES.index(name) for name in TIER1_NAMES)
TIER2_IDS = tuple(CLASS_NAMES.index(name) for name in TIER2_NAMES)

# Ngưỡng pixel tối thiểu trên mask 1280×720 để tránh chọn ảnh chỉ có vài pixel nhiễu.
SMALL_CLASS_IDS = {
    CLASS_NAMES.index("traffic light"),
    CLASS_NAMES.index("pole"),
    CLASS_NAMES.index("traffic sign"),
}
MIN_SMALL_PX = 100
MIN_REGULAR_PX = 300

# Trọng số ưu tiên khi xếp hạng ảnh (ưu tiên lớp cực hiếm nhất).
CLASS_PRIORITY = {
    CLASS_NAMES.index("train"): 20.0,
    CLASS_NAMES.index("motorcycle"): 10.0,
    CLASS_NAMES.index("bicycle"): 9.0,
    CLASS_NAMES.index("rider"): 9.0,
    CLASS_NAMES.index("traffic light"): 6.0,
    CLASS_NAMES.index("bus"): 5.0,
    CLASS_NAMES.index("wall"): 4.0,
    CLASS_NAMES.index("pole"): 3.0,
    CLASS_NAMES.index("traffic sign"): 3.0,
    CLASS_NAMES.index("fence"): 2.0,
    CLASS_NAMES.index("terrain"): 2.0,
}

# Bảng ánh xạ chuẩn Cityscapes labelId (0..33) -> trainId (0..18, 255 = ignore),
# dùng cho các bộ như NightCity lưu mask dạng *_labelIds.png.
CITYSCAPES_LABEL_ID_TO_TRAIN_ID = np.full(256, IGNORE, dtype=np.uint8)
for _lid, _tid in (
    (7, 0),   # road
    (8, 1),   # sidewalk
    (11, 2),  # building
    (12, 3),  # wall
    (13, 4),  # fence
    (17, 5),  # pole
    (19, 6),  # traffic light
    (20, 7),  # traffic sign
    (21, 8),  # vegetation
    (22, 9),  # terrain
    (23, 10), # sky
    (24, 11), # person
    (25, 12), # rider
    (26, 13), # car
    (27, 14), # truck
    (28, 15), # bus
    (31, 16), # train
    (32, 17), # motorcycle
    (33, 18), # bicycle
):
    CITYSCAPES_LABEL_ID_TO_TRAIN_ID[_lid] = _tid

# Map tên nhãn Mapillary Vistas (v1.2 và v2.0) sang trainId Cityscapes 0..18.
MAPILLARY_NAME_TO_TRAIN_ID = {
    # 0: road
    "construction--flat--road": 0,
    "construction--flat--service-lane": 0,
    "construction--flat--crosswalk-plain": 0,
    "construction--flat--bike-lane": 0,
    "marking--discrete--crosswalk-zebra": 0,
    "marking--continuous--solid": 0,
    "marking--continuous--dashed": 0,
    "marking--discrete--arrow--left": 0,
    "marking--discrete--arrow--right": 0,
    "marking--discrete--arrow--straight": 0,
    "marking--discrete--arrow--split-left-or-straight": 0,
    "marking--discrete--arrow--split-right-or-straight": 0,
    "marking--discrete--stop-line": 0,
    "marking--discrete--symbol--bicycle": 0,
    "marking--discrete--text": 0,
    "marking--discrete--other-marking": 0,
    "marking--only-other-marking": 0,
    "marking--general": 0,
    "marking--crosswalk-zebra": 0,
    "object--manhole": 0,
    "object--catch-basin": 0,
    # 1: sidewalk
    "construction--flat--sidewalk": 1,
    "construction--flat--curb": 1,
    "construction--flat--curb-cut": 1,
    "construction--flat--pedestrian-area": 1,
    # 2: building
    "construction--structure--building": 2,
    "construction--structure--garage": 2,
    # 3: wall
    "construction--barrier--wall": 3,
    "construction--barrier--retaining-wall": 3,
    # 4: fence
    "construction--barrier--fence": 4,
    "construction--barrier--guard-rail": 4,
    # 5: pole
    "object--support--pole": 5,
    "object--support--utility-pole": 5,
    "object--support--traffic-sign-frame": 5,
    "object--street-light": 5,
    # 6: traffic light
    "object--traffic-light": 6,
    "object--traffic-light--general-single": 6,
    "object--traffic-light--general-upright": 6,
    "object--traffic-light--general-horizontal": 6,
    "object--traffic-light--pedestrians": 6,
    "object--traffic-light--cyclists": 6,
    "object--traffic-light--other": 6,
    # 7: traffic sign
    "object--sign--front": 7,
    "object--sign--back": 7,
    "object--sign--information": 7,
    "object--sign--store": 7,
    "object--traffic-sign--front": 7,
    "object--traffic-sign--back": 7,
    "object--traffic-sign--direction-front": 7,
    "object--traffic-sign--direction-back": 7,
    "object--traffic-sign--ambiguous": 7,
    "object--traffic-sign--information-parking": 7,
    "object--traffic-sign--temporary-front": 7,
    "object--traffic-sign--temporary-back": 7,
    # 8: vegetation
    "nature--vegetation": 8,
    # 9: terrain
    "nature--terrain": 9,
    "nature--sand": 9,
    "nature--soil": 9,
    # 10: sky
    "nature--sky": 10,
    # 11: person
    "human--person": 11,
    "human--person--individual": 11,
    "human--person--person-group": 11,
    # 12: rider
    "human--rider--bicyclist": 12,
    "human--rider--motorcyclist": 12,
    "human--rider--other-rider": 12,
    # 13: car
    "object--vehicle--car": 13,
    # 14: truck
    "object--vehicle--truck": 14,
    # 15: bus
    "object--vehicle--bus": 15,
    # 16: train
    "object--vehicle--on-rails": 16,
    # 17: motorcycle
    "object--vehicle--motorcycle": 17,
    # 18: bicycle
    "object--vehicle--bicycle": 18,
}


def sanitize_stem(text):
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", text).strip("_")
    if not cleaned:
        raise ValueError(f"Không tạo được stem hợp lệ từ: {text!r}")
    return cleaned


def aspect_crop_box(w, h, target_ratio=TARGET_RATIO):
    """Tính khung crop giữ đúng tỉ lệ 16:9 trước khi resize để không kéo giãn vật thể."""
    ratio = w / h
    if abs(ratio - target_ratio) < 1e-3:
        return None
    if ratio > target_ratio:
        new_w = max(1, round(h * target_ratio))
        left = (w - new_w) // 2
        return (left, 0, left + new_w, h)
    new_h = max(1, round(w / target_ratio))
    # Giữ phần dưới nhiều hơn một chút (đường + xe + đèn) thay vì cắt mất mặt đường.
    top = min(h - new_h, int((h - new_h) * 0.6))
    return (0, top, w, top + new_h)


def standardize_mask(mask_arr):
    """Chuẩn hóa riêng mask trainId về đúng 1280×720 (nhanh hơn nhiều cho bước lọc)."""
    mask_img = Image.fromarray(mask_arr.astype(np.uint8), mode="L")
    box = aspect_crop_box(*mask_img.size)
    if box is not None:
        mask_img = mask_img.crop(box)
    if mask_img.size != (TARGET_W, TARGET_H):
        mask_img = mask_img.resize((TARGET_W, TARGET_H), Image.Resampling.NEAREST)
    mask_out = np.asarray(mask_img, dtype=np.uint8)
    if np.any((mask_out >= NUM_CLASSES) & (mask_out != IGNORE)):
        raise ValueError("Mask sau chuẩn hóa có giá trị ngoài 0–18 và 255.")
    return mask_out


def standardize_pair(image, mask_arr):
    """Chuẩn hóa ảnh RGB và mask trainId về đúng 1280×720."""
    box = aspect_crop_box(*image.size)
    if box is not None:
        image = image.crop(box)
    if image.size != (TARGET_W, TARGET_H):
        image = image.resize((TARGET_W, TARGET_H), Image.Resampling.BILINEAR)
    return image, standardize_mask(mask_arr)


def fast_mean_luma(img_path):
    """Ước lượng độ sáng trung bình nhanh (dùng JPEG draft 1/8 scale khi có thể)."""
    with Image.open(img_path) as img:
        img.draft("L", (320, 180))
        gray = img.convert("L")
        if gray.width > 320:
            gray = gray.resize((320, 180), Image.Resampling.BILINEAR)
        return float(np.asarray(gray, dtype=np.float32).mean())


def build_mapillary_lut(mapillary_root):
    candidates = [
        mapillary_root / "config_v2.0.json",
        mapillary_root / "config.json",
        *mapillary_root.glob("config*.json"),
    ]
    cfg_path = next((p for p in candidates if p.is_file()), None)
    if cfg_path is None:
        raise FileNotFoundError(
            f"Không tìm thấy config.json hoặc config_v2.0.json trong {mapillary_root}"
        )
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    labels = data["labels"]
    lut = np.full(max(256, len(labels)), IGNORE, dtype=np.uint8)
    for idx, entry in enumerate(labels):
        name = entry.get("name", "")
        if name in MAPILLARY_NAME_TO_TRAIN_ID:
            lut[idx] = MAPILLARY_NAME_TO_TRAIN_ID[name]
        elif name.startswith("object--traffic-light"):
            lut[idx] = 6
        elif name.startswith("object--traffic-sign") or name.startswith("object--sign--"):
            lut[idx] = 7
        elif name.startswith("human--rider"):
            lut[idx] = 12
        elif name.startswith("human--person"):
            lut[idx] = 11
    return lut, cfg_path.name


def discover_acdc(root, conditions=("night", "rain"), splits=("train", "val")):
    """Tìm cặp ảnh/mask trainId trong cây thư mục chuẩn của ACDC."""
    root = Path(root)
    rgb_root = root / "rgb_anon" if (root / "rgb_anon").is_dir() else root
    gt_root = root / "gt" if (root / "gt").is_dir() else root
    pairs = []
    for cond in conditions:
        for split in splits:
            img_dir = rgb_root / cond / split
            if not img_dir.is_dir():
                continue
            for img_path in sorted(img_dir.rglob("*_rgb_anon.png")):
                rel = img_path.relative_to(rgb_root)
                mask_name = img_path.name.replace("_rgb_anon.png", "_gt_labelTrainIds.png")
                mask_path = gt_root / rel.parent / mask_name
                if mask_path.is_file():
                    stem = sanitize_stem(f"acdc_{cond}_{img_path.stem.removesuffix('_rgb_anon')}")
                    pairs.append((f"acdc_{cond}", stem, img_path, mask_path, cond == "night"))
    return pairs


def discover_nightcity(root):
    """Tìm cặp ảnh/mask (labelIds hoặc labelTrainIds) trong NightCity / NightCity+."""
    root = Path(root)
    img_candidates = [
        root / "NightCity-images" / "images" / "train",
        root / "images" / "train",
        root / "train" / "img",
        root / "images",
    ]
    lbl_candidates = [
        root / "NightCity-label" / "NightCity-label" / "label" / "train",
        root / "NightCity-label" / "label" / "train",
        root / "label" / "train",
        root / "labels" / "train",
        root / "train" / "label",
        root / "labels",
    ]
    img_dir = next((p for p in img_candidates if p.is_dir()), root)
    lbl_dir = next((p for p in lbl_candidates if p.is_dir()), root)
    mask_map = {}
    for p in lbl_dir.rglob("*.png"):
        if "color" in p.name.lower() or any(part.lower() == "color" for part in p.parts):
            continue
        key = p.stem
        for suffix in (
            "_gtCoarse_labelTrainIds", "_gtFine_labelTrainIds",
            "_labelTrainIds", "_labelIds", "_train_id",
        ):
            key = key.removesuffix(suffix)
        mask_map[key] = p
    pairs = []
    for ext in ("*.png", "*.jpg", "*.jpeg"):
        for img_path in sorted(img_dir.rglob(ext)):
            if "label" in img_path.name.lower() or "color" in img_path.name.lower():
                continue
            if any(part.lower() in {"color", "label", "labels"} for part in img_path.parts):
                continue
            key = img_path.stem.removesuffix("_leftImg8bit")
            mask_path = mask_map.get(key)
            if mask_path is not None:
                stem = sanitize_stem(f"nightcity_{key}")
                pairs.append(("nightcity", stem, img_path, mask_path, True))
    return pairs


def discover_mapillary(root, splits=("training", "validation")):
    """Tìm cặp ảnh/mask (v1.2 hoặc v2.0) trong Mapillary Vistas."""
    root = Path(root)
    pairs = []
    for split in splits:
        img_dir = root / split / "images"
        lbl_dir = next(
            (p for p in (root / split / "v2.0" / "labels", root / split / "labels") if p.is_dir()),
            None,
        )
        if not img_dir.is_dir() or lbl_dir is None:
            continue
        for img_path in sorted(img_dir.glob("*.jpg")):
            mask_path = lbl_dir / f"{img_path.stem}.png"
            if mask_path.is_file():
                stem = sanitize_stem(f"mapillary_{img_path.stem}")
                pairs.append(("mapillary", stem, img_path, mask_path, False))
    return pairs


def discover_muses(root, splits=("train", "val")):
    """Tìm cặp ảnh RGB + mask trainId nhóm night+rain trong MUSES."""
    root = Path(root)
    pairs = []
    for img_path in sorted(root.rglob("*.png")):
        lower = str(img_path).lower()
        if "frame_camera" not in lower or "night" not in lower or "rain" not in lower:
            continue
        if not any(f"/{s}/" in lower.replace("\\", "/") for s in splits):
            continue
        mask_path = Path(str(img_path).replace("frame_camera", "gt_semantic"))
        mask_candidates = [
            mask_path.with_name(mask_path.stem + "_gt_labelTrainIds.png"),
            mask_path.with_name(mask_path.stem + "_labelTrainIds.png"),
            mask_path,
        ]
        found = next((p for p in mask_candidates if p.is_file()), None)
        if found is not None:
            stem = sanitize_stem(f"muses_nightrain_{img_path.stem}")
            pairs.append(("muses_nightrain", stem, img_path, found, True))
    return pairs


def read_raw_mask(mask_path, mapillary_lut=None):
    with Image.open(mask_path) as src:
        arr = np.array(src)
    if arr.ndim != 2:
        raise ValueError(f"Mask không phải 1 kênh (index/trainId): {mask_path}")
    if mapillary_lut is not None:
        if arr.max() >= len(mapillary_lut):
            raise ValueError(f"Index lớp vượt quá config Mapillary: {mask_path}")
        return mapillary_lut[arr]
    arr = arr.astype(np.uint8)
    if mask_path.name.endswith("_labelIds.png") or (
        "trainid" not in mask_path.name.lower()
        and np.any((arr >= NUM_CLASSES) & (arr <= 33))
    ):
        return CITYSCAPES_LABEL_ID_TO_TRAIN_ID[arr]
    # Một số bản nhãn dùng giá trị >18 ngoài 255 -> chuyển về IGNORE.
    arr = np.where(arr < NUM_CLASSES, arr, IGNORE).astype(np.uint8)
    return arr


def evaluate_candidate(mask_out, img_path, is_night_or_rain):
    """Kiểm tra điều kiện lớp yếu trên mask trước, chỉ đọc độ sáng ảnh khi cần."""
    counts = np.bincount(mask_out.ravel(), minlength=256)[:NUM_CLASSES]
    tier1_hit = []
    tier2_hit = []
    score = 0.0
    for cid in TIER1_IDS:
        threshold = MIN_SMALL_PX if cid in SMALL_CLASS_IDS else MIN_REGULAR_PX
        if counts[cid] >= threshold:
            tier1_hit.append(CLASS_NAMES[cid])
            score += CLASS_PRIORITY[cid] * (1.0 + np.log1p(counts[cid] / threshold))
    for cid in TIER2_IDS:
        threshold = MIN_SMALL_PX if cid in SMALL_CLASS_IDS else MIN_REGULAR_PX
        if counts[cid] >= threshold:
            tier2_hit.append(CLASS_NAMES[cid])
            score += CLASS_PRIORITY[cid] * (0.5 + 0.5 * np.log1p(counts[cid] / threshold))

    # Loại sớm nếu không có Tier 1 và cũng không đủ 2 lớp Tier 2 (không cần giải mã ảnh RGB).
    if not tier1_hit and len(tier2_hit) < 2:
        return None
    luma = fast_mean_luma(img_path)
    dark_scene = is_night_or_rain or luma < 85.0
    if not tier1_hit and not dark_scene:
        return None
    if dark_scene:
        score *= 1.35
    return {
        "score": float(score),
        "tier1": tier1_hit,
        "tier2": tier2_hit,
        "counts": counts,
        "dark_scene": dark_scene,
        "mean_luma": round(luma, 1),
    }


def process_source(name, pairs, limit, mapillary_lut=None, min_ratio=None, max_ratio=None, workers=12):
    def inspect_one(entry):
        source_tag, stem, img_path, mask_path, is_night_or_rain = entry
        with Image.open(img_path) as hdr:
            w, h = hdr.size
        ratio = w / h
        if (min_ratio is not None and ratio < min_ratio) or (max_ratio is not None and ratio > max_ratio):
            return "ratio", None
        mask_arr = read_raw_mask(mask_path, mapillary_lut=mapillary_lut)
        std_mask = standardize_mask(mask_arr)
        verdict = evaluate_candidate(std_mask, img_path, is_night_or_rain)
        if verdict is None:
            return "skip", None
        return "ok", {
            "source": source_tag,
            "stem": stem,
            "orig_image": str(img_path),
            "orig_mask": str(mask_path),
            "orig_size": f"{w}x{h}",
            "mean_luma": verdict["mean_luma"],
            "dark_scene": verdict["dark_scene"],
            "score": round(verdict["score"], 2),
            "tier1": verdict["tier1"],
            "tier2": verdict["tier2"],
            "counts": verdict["counts"],
            "is_night_or_rain": is_night_or_rain,
        }

    selected = []
    skipped_ratio = 0
    total = len(pairs)
    start = monotonic()
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for idx, (status, item) in enumerate(pool.map(inspect_one, pairs), 1):
            if status == "ratio":
                skipped_ratio += 1
            elif status == "ok":
                selected.append(item)
            if idx % 500 == 0 or idx == total:
                elapsed = monotonic() - start
                print(
                    f"[{name}] {idx}/{total} | bỏ tỉ lệ {skipped_ratio} | "
                    f"đạt lọc {len(selected)} | {elapsed:.1f}s",
                    flush=True,
                )
    selected.sort(key=lambda item: (-item["score"], item["stem"]))
    kept = selected[:limit] if limit and limit > 0 else selected
    print(
        f"[{name}] Xong: quét {total} cặp | bỏ tỉ lệ {skipped_ratio} | "
        f"đạt lọc lớp yếu {len(selected)} | giữ {len(kept)}",
        flush=True,
    )
    return kept


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acdc", type=Path, help="Thư mục gốc ACDC (chứa rgb_anon/ và gt/)")
    parser.add_argument("--acdc-conditions", nargs="+", default=["night", "rain"])
    parser.add_argument("--nightcity", type=Path, help="Thư mục gốc NightCity / NightCity+")
    parser.add_argument("--mapillary", type=Path, help="Thư mục gốc Mapillary Vistas")
    parser.add_argument("--muses", type=Path, help="Thư mục gốc MUSES")
    parser.add_argument("--max-acdc", type=int, default=600)
    parser.add_argument("--max-nightcity", type=int, default=1000)
    parser.add_argument("--max-mapillary", type=int, default=800)
    parser.add_argument("--max-muses", type=int, default=500)
    parser.add_argument("--output", type=Path, default=Path("external_data/external_v1"))
    parser.add_argument("--zip-out", type=Path, help="Đóng gói thêm file ZIP (vd. m33_external_v1.zip)")
    parser.add_argument("--splits-dir", type=Path, default=Path("splits"))
    parser.add_argument("--write-split", type=Path, help="Ghi file split train mới (vd. splits/train_v1.txt)")
    parser.add_argument("--workers", type=int, default=12, help="Số luồng song song đọc/ghi ảnh (mặc định 12)")
    parser.add_argument("--dry-run", action="store_true", help="Chỉ quét và in thống kê, không ghi ảnh/mask")
    args = parser.parse_args()

    if not any((args.acdc, args.nightcity, args.mapillary, args.muses)):
        parser.error("Cần cung cấp ít nhất một nguồn dữ liệu (--acdc, --nightcity, --mapillary, --muses).")

    all_kept = []
    mapillary_lut = None
    if args.acdc:
        pairs = discover_acdc(args.acdc, conditions=tuple(args.acdc_conditions))
        all_kept.extend(process_source("acdc", pairs, args.max_acdc, workers=args.workers))
    if args.nightcity:
        pairs = discover_nightcity(args.nightcity)
        all_kept.extend(process_source("nightcity", pairs, args.max_nightcity, workers=args.workers))
    if args.mapillary:
        mapillary_lut, cfg_name = build_mapillary_lut(args.mapillary)
        print(f"[mapillary] Đã nạp bảng map từ {cfg_name}", flush=True)
        pairs = discover_mapillary(args.mapillary)
        all_kept.extend(
            process_source("mapillary", pairs, args.max_mapillary,
                           mapillary_lut=mapillary_lut, min_ratio=1.5, max_ratio=2.0,
                           workers=args.workers)
        )
    if args.muses:
        pairs = discover_muses(args.muses)
        all_kept.extend(process_source("muses", pairs, args.max_muses, workers=args.workers))

    # Thống kê số ảnh chứa từng lớp yếu trong tập đã chọn.
    coverage = {name: 0 for name in (*TIER1_NAMES, *TIER2_NAMES)}
    for item in all_kept:
        for name in coverage:
            cid = CLASS_NAMES.index(name)
            threshold = MIN_SMALL_PX if cid in SMALL_CLASS_IDS else MIN_REGULAR_PX
            if item["counts"][cid] >= threshold:
                coverage[name] += 1
    print(f"\nTổng số ảnh bổ sung đạt chuẩn: {len(all_kept)}")
    print("Phủ lớp yếu (số ảnh đạt ngưỡng pixel): " + ", ".join(f"{k}: {v}" for k, v in coverage.items()))

    if args.dry_run or not all_kept:
        return

    img_out = args.output / "images" / "train"
    lbl_out = args.output / "labels" / "train"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    seen_stems = set()
    for item in all_kept:
        stem = item["stem"]
        if stem in seen_stems:
            raise ValueError(f"Trùng stem sau chuẩn hóa: {stem}")
        seen_stems.add(stem)

    def write_one(item):
        stem = item["stem"]
        lut = mapillary_lut if item["source"] == "mapillary" else None
        with Image.open(item["orig_image"]) as raw_img:
            rgb = raw_img.convert("RGB")
        mask_arr = read_raw_mask(Path(item["orig_mask"]), mapillary_lut=lut)
        std_img, std_mask = standardize_pair(rgb, mask_arr)
        std_img.save(img_out / f"{stem}.jpg", format="JPEG", quality=95)
        Image.fromarray(std_mask, mode="L").save(lbl_out / f"{stem}_train_id.png", format="PNG")
        return (
            stem, item["source"], item["orig_size"], item["mean_luma"], item["dark_scene"],
            item["score"], ";".join(item["tier1"]), ";".join(item["tier2"]),
            *(int(item["counts"][CLASS_NAMES.index(n)]) for n in (*TIER1_NAMES, *TIER2_NAMES)),
            item["orig_image"],
        )

    manifest_rows = []
    write_start = monotonic()
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for idx, row in enumerate(pool.map(write_one, all_kept), 1):
            manifest_rows.append(row)
            if idx % 200 == 0 or idx == len(all_kept):
                print(f"[ghi file] {idx}/{len(all_kept)} | {monotonic() - write_start:.1f}s", flush=True)

    manifest_path = args.output / "manifest_v1.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "stem", "source", "orig_size", "mean_luma", "dark_scene", "score",
            "tier1_classes", "tier2_classes",
            *(f"px_{n.replace(' ', '_')}" for n in (*TIER1_NAMES, *TIER2_NAMES)),
            "orig_image",
        ])
        writer.writerows(manifest_rows)
    print(f"Đã ghi {len(manifest_rows)} cặp ảnh/mask và {manifest_path}")

    if args.write_split:
        base_train = read_ids(args.splits_dir, "train")
        reserved = set(base_train) | set(read_ids(args.splits_dir, "minival")) | set(read_ids(args.splits_dir, "test"))
        new_ids = [item["stem"] for item in all_kept]
        overlap = reserved & set(new_ids)
        if overlap:
            raise ValueError(f"Stem ảnh ngoài trùng với split BDD100K hiện có: {sorted(overlap)[:5]}")
        args.write_split.parent.mkdir(parents=True, exist_ok=True)
        args.write_split.write_text("\n".join([*base_train, *new_ids]) + "\n", encoding="utf-8")
        print(f"Đã ghi {args.write_split} ({len(base_train)} gốc + {len(new_ids)} ngoài = {len(base_train) + len(new_ids)} ảnh)")

    if args.zip_out:
        args.zip_out.parent.mkdir(parents=True, exist_ok=True)
        root_name = args.output.name
        with ZipFile(args.zip_out, "w", compression=ZIP_DEFLATED) as archive:
            for file_path in sorted(args.output.rglob("*")):
                if file_path.is_file():
                    archive.write(file_path, arcname=str(Path(root_name) / file_path.relative_to(args.output)))
        print(f"Đã đóng gói {args.zip_out}")


if __name__ == "__main__":
    main()
