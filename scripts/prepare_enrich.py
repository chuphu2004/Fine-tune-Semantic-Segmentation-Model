"""Lọc bỏ ảnh trùng với data_v1 từ bdd_enrich_seg.zip và chuẩn hóa về 1280×720 + _train_id.png.

Mặc định giữ:
  - Toàn bộ `iddaw` (140 ảnh mưa/sương/thiếu sáng giàu motorcycle & rider)
  - Các ảnh `nightcity` chưa có trong `splits/train_v1.txt` (39 ảnh)
  - Tùy chọn `--include-cs-train` (23 ảnh `train` của Cityscapes) và `--include-kitti-train`
"""

import argparse
import csv
import io
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image

from scripts.prepare_external_v1 import standardize_pair
from src.segformer_b0.constants import IGNORE, NUM_CLASSES
from src.segformer_b0.datasets import read_ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, required=True, help="Đường dẫn tới bdd_enrich_seg.zip")
    parser.add_argument("--splits-dir", type=Path, default=Path("splits"))
    parser.add_argument("--output", type=Path, default=Path("external_data/external_enrich"))
    parser.add_argument("--zip-out", type=Path, help="Đóng gói thêm file ZIP (vd. external_enrich.zip)")
    parser.add_argument("--include-cs-train", action="store_true", help="Lấy thêm ảnh Cityscapes có lớp train (>=0.08%%)")
    parser.add_argument("--include-kitti-train", action="store_true", help="Lấy thêm ảnh KITTI có lớp train (>=0.08%%)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    reserved_nc = set()
    if (args.splits_dir / "train_v1.txt").is_file():
        reserved_nc = {
            s.removeprefix("nightcity_")
            for s in read_ids(args.splits_dir, "train_v1")
            if s.startswith("nightcity_")
        }

    with ZipFile(args.zip) as archive:
        rows = list(csv.DictReader(io.StringIO(archive.read("bdd_enrich_seg/review.csv").decode("utf-8"))))
        kept = []
        skipped = {"nightcity_dup": 0, "cityscapes_skip": 0, "kitti_skip": 0}
        for row in rows:
            src = row["source"]
            stem = Path(row["file"]).stem
            if src == "iddaw":
                kept.append(row)
            elif src == "nightcity":
                nc_key = stem.removeprefix("nightcity_train_")
                if nc_key in reserved_nc:
                    skipped["nightcity_dup"] += 1
                    continue
                kept.append(row)
            elif src == "cityscapes":
                if args.include_cs_train and float(row["%train"]) >= 0.08:
                    kept.append(row)
                else:
                    skipped["cityscapes_skip"] += 1
            elif src == "kitti":
                if args.include_kitti_train and float(row["%train"]) >= 0.08:
                    kept.append(row)
                else:
                    skipped["kitti_skip"] += 1

        by_src = {}
        for r in kept:
            by_src[r["source"]] = by_src.get(r["source"], 0) + 1
        print(f"Tổng trong ZIP: {len(rows)} | Bỏ: {skipped} | Giữ: {len(kept)} {by_src}")
        if args.dry_run or not kept:
            return

        img_out = args.output / "images" / "train"
        lbl_out = args.output / "labels" / "train"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        out_stems = []
        for row in kept:
            stem = Path(row["file"]).stem
            out_stem = f"enrich_{stem}"
            img_bytes = archive.read(f"bdd_enrich_seg/images/{row['file']}")
            lbl_bytes = archive.read(f"bdd_enrich_seg/labels/{stem}.png")
            rgb = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            mask_arr = np.array(Image.open(io.BytesIO(lbl_bytes)), dtype=np.uint8)
            if np.any((mask_arr >= NUM_CLASSES) & (mask_arr != IGNORE)):
                raise ValueError(f"Mask có giá trị ngoài 0–18/255: {stem}")
            std_img, std_mask = standardize_pair(rgb, mask_arr)
            std_img.save(img_out / f"{out_stem}.jpg", format="JPEG", quality=95)
            Image.fromarray(std_mask, mode="L").save(lbl_out / f"{out_stem}_train_id.png", format="PNG")
            out_stems.append(out_stem)

        (args.output / "enrich_stems.txt").write_text("\n".join(out_stems) + "\n", encoding="utf-8")
        print(f"Đã xuất {len(out_stems)} cặp 1280×720 chuẩn _train_id.png tại {args.output}")

    if args.zip_out:
        args.zip_out.parent.mkdir(parents=True, exist_ok=True)
        root_name = args.output.name
        with ZipFile(args.zip_out, "w", compression=ZIP_DEFLATED) as out_zip:
            for file_path in sorted(args.output.rglob("*")):
                if file_path.is_file():
                    out_zip.write(file_path, arcname=str(Path(root_name) / file_path.relative_to(args.output)))
        print(f"Đã đóng gói {args.zip_out}")


if __name__ == "__main__":
    main()
