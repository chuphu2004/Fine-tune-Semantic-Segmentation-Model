"""Lấy ZIP từ Drive hoặc Kaggle và chuẩn bị dữ liệu trên ổ cục bộ của Colab."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile, is_zipfile


KAGGLE_DATASET = "solesensei/solesensei_bdd100k/2"
KAGGLE_ARCHIVE = "solesensei_bdd100k.zip"
SEG_ROOT = "bdd100k_seg/bdd100k/seg/"
SEG_FILES = (
    (SEG_ROOT + "images/train/", ".jpg"),
    (SEG_ROOT + "images/val/", ".jpg"),
    (SEG_ROOT + "labels/train/", "_train_id.png"),
    (SEG_ROOT + "labels/val/", "_train_id.png"),
)


def prepare(archives, destination, *, kaggle_direct=False):
    expected = [
        {"name": path.name, "bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
        for path in archives
    ]
    marker = destination / ".m33_archives.json"
    if marker.is_file() and json.loads(marker.read_text(encoding="utf-8")) == expected:
        print(f"Dữ liệu đã sẵn sàng ở {destination}")
        return
    if destination.exists():
        raise SystemExit(f"{destination} đã tồn tại và không khớp ZIP. Hãy chọn thư mục đích khác.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".m33-data-") as temporary:
        root = Path(temporary)
        extracted = root / "extracted"
        extracted.mkdir()
        for source in archives:
            if kaggle_direct:
                # File Kaggle đã nằm trên ổ Colab, dùng ngay thay vì copy thêm 8 GB.
                local_zip = source
                print(f"Giải nén ảnh và mask segmentation từ {source.name}", flush=True)
            else:
                local_zip = root / "data.zip"
                print(f"Copy và giải nén {source.name}", flush=True)
                shutil.copyfile(source, local_zip)

            with ZipFile(local_zip) as archive:
                members = None
                if kaggle_direct:
                    # Bỏ qua ảnh 100K, ảnh test, mask màu và các nhãn ngoài semantic segmentation.
                    members = [
                        name for name in archive.namelist()
                        if any(name.startswith(prefix) and name.endswith(suffix) for prefix, suffix in SEG_FILES)
                    ]
                    if not members:
                        raise ValueError(f"ZIP không chứa thư mục segmentation tại {SEG_ROOT}")
                archive.extractall(extracted, members=members)

            if not kaggle_direct:
                local_zip.unlink()
        (extracted / marker.name).write_text(json.dumps(expected, indent=2), encoding="utf-8")
        extracted.rename(destination)


def prepare_from_kaggle(destination):
    cache = destination.parent / ".m33-kaggle-bdd100k-v2"
    archive = cache / KAGGLE_ARCHIVE
    if not is_zipfile(archive):
        cache.mkdir(parents=True, exist_ok=True)
        print("Tải BDD100K từ Kaggle vào ổ Colab. ZIP khoảng 8,2 GB.", flush=True)
        subprocess.run([
            "kaggle", "datasets", "download", KAGGLE_DATASET,
            "--path", str(cache),
        ], check=True)
    if not is_zipfile(archive):
        raise ValueError(f"File tải về không phải ZIP hoàn chỉnh: {archive}")
    prepare([archive], destination, kaggle_direct=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--download-kaggle", action="store_true", help="Tải bản Kaggle version 2 thẳng vào Colab")
    parser.add_argument("archives", nargs="*", type=Path)
    args = parser.parse_args()
    if args.download_kaggle == bool(args.archives):
        parser.error("Chọn --download-kaggle hoặc cung cấp đường dẫn các ZIP trên Drive.")
    if args.download_kaggle:
        prepare_from_kaggle(args.destination)
    else:
        prepare(args.archives, args.destination)


if __name__ == "__main__":
    main()
