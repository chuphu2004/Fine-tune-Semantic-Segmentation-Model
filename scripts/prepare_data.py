"""Copy ZIP về Colab rồi giải nén vào một thư mục local hoàn chỉnh."""

import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile


def prepare(archives, destination):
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
            local_zip = root / "data.zip"
            print(f"Copy và giải nén {source.name}", flush=True)
            shutil.copyfile(source, local_zip)
            with ZipFile(local_zip) as archive:
                archive.extractall(extracted)
            local_zip.unlink()
        (extracted / marker.name).write_text(json.dumps(expected, indent=2), encoding="utf-8")
        extracted.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("archives", nargs="+", type=Path)
    args = parser.parse_args()
    prepare(args.archives, args.destination)


if __name__ == "__main__":
    main()
