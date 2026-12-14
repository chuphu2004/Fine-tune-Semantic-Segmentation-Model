"""Lọc ảnh sinh AI chất lượng cao từ synth_gen_1500.zip để chuẩn bị data_v3:
- Giữ toàn bộ `3_m33` có `qc_pass=True` (500 ảnh SDXL + SAM3/B2, gồm 171 ảnh `train`).
- Lọc `1_phu_ngay` và `2_phu_dark_dem` theo ngưỡng `qc_miou >= 0.42` để loại các ca biến dạng nặng.
- Xuất gói ZIP chuẩn `synth_v3/{images,labels}/train/` + `synth_v3_stems.txt` (không cần thư viện ngoài).
"""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def filter_synth_zip(src_zip, zip_out, *, min_qc_miou=0.42):
    counts = {"1_phu_ngay": 0, "2_phu_dark_dem": 0, "3_m33": 0}
    dropped = {"1_phu_ngay": 0, "2_phu_dark_dem": 0, "3_m33": 0}
    stems = []

    zip_out.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(src_zip) as src, ZipFile(zip_out, "w", compression=ZIP_DEFLATED) as dst:
        for sub in ("1_phu_ngay", "2_phu_dark_dem", "3_m33"):
            prov_bytes = src.read(f"synth_gen_1500/{sub}/provenance.jsonl")
            for line in prov_bytes.decode("utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                stem = row["name"]
                if sub == "3_m33":
                    ok = bool(row.get("qc_pass"))
                else:
                    ok = float(row.get("qc_miou", 0.0)) >= min_qc_miou
                if not ok:
                    dropped[sub] += 1
                    continue

                img_entry = f"synth_gen_1500/{sub}/images/{stem}.jpg"
                lbl_entry = f"synth_gen_1500/{sub}/labels/{stem}_train_id.png"
                dst.writestr(f"synth_v3/images/train/{stem}.jpg", src.read(img_entry))
                dst.writestr(f"synth_v3/labels/train/{stem}_train_id.png", src.read(lbl_entry))
                stems.append(stem)
                counts[sub] += 1

        dst.writestr("synth_v3_stems.txt", "\n".join(stems) + "\n")

    size_mb = zip_out.stat().st_size / 2**20
    print(f"Giữ: {counts} (tổng {len(stems)} ảnh) | Bỏ: {dropped}")
    print(f"Đã xuất {zip_out} ({size_mb:.1f} MiB)")
    return stems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src-zip", type=Path, required=True)
    parser.add_argument("--zip-out", type=Path, required=True)
    parser.add_argument("--min-qc-miou", type=float, default=0.42)
    args = parser.parse_args()
    filter_synth_zip(args.src_zip, args.zip_out, min_qc_miou=args.min_qc_miou)


if __name__ == "__main__":
    main()
