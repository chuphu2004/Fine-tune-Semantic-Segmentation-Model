"""Fetch the official Cityscapes checkpoint and keep its verified model weights only."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
from numpy.core.multiarray import scalar
import requests
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.constants import CLASS_NAMES  # noqa: E402

DOWNLOAD = "https://drive.usercontent.google.com/download"
PARAMS = {"id": "1VOpcMY9rTiHcx13nkFYLlX6llxAAZTEK", "export": "download", "confirm": "t"}
RAW_SIZE = 353_780_689
RAW_SHA256 = "967c2e91519c404ff15d5a12b2e53da1a7dc5b0aefd0a083339b441ecaadee4e"


def download(dest):
    size = 8 * 1024**2
    spans = [(start, min(start + size, RAW_SIZE) - 1) for start in range(0, RAW_SIZE, size)]
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix="segman_download_") as temp:
        temp = Path(temp)

        def fetch(span):
            start, end = span
            expected = f"bytes {start}-{end}/{RAW_SIZE}"
            part = temp / str(start)
            for attempt in range(3):
                try:
                    with requests.get(DOWNLOAD, params={**PARAMS, "r": start},
                                      headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
                                      stream=True, timeout=(20, 90)) as response:
                        response.raise_for_status()
                        if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                            raise ValueError(f"Google Drive did not return the requested checkpoint bytes {start}–{end}")
                        with part.open("wb") as output:
                            for chunk in response.iter_content(chunk_size=1024**2):
                                output.write(chunk)
                    if part.stat().st_size != end - start + 1:
                        raise ValueError(f"Incomplete checkpoint chunk {start}–{end}")
                    return part
                except (requests.RequestException, ValueError) as error:
                    if attempt == 2:
                        raise RuntimeError(f"Could not fetch official SegMAN weights: {error}") from error

        with ThreadPoolExecutor(max_workers=8) as pool:
            parts = list(pool.map(fetch, spans))
        with dest.open("wb") as output:
            for part in parts:
                with part.open("rb") as stream:
                    shutil.copyfileobj(stream, output)


def extract_weights(raw, output):
    with raw.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != RAW_SHA256:
        raise ValueError(f"Official Cityscapes checkpoint SHA-256 mismatch: {actual}")
    # The verified original also contains optimizer learning rates serialized as NumPy scalars.
    allow = [(scalar, "numpy.core.multiarray.scalar"), np.dtype, np.dtypes.Float64DType]
    with torch.serialization.safe_globals(allow):
        official = torch.load(raw, map_location="cpu", weights_only=True)
    names = tuple(official["meta"]["CLASSES"])
    if names != CLASS_NAMES:
        raise ValueError(f"SegMAN checkpoint class order mismatch: {names}")
    staged = output.with_suffix(".part")
    torch.save({"class_names": names, "state_dict": official["state_dict"], "source_sha256": actual}, staged)
    staged.replace(output)
    print(f"Verified official checkpoint, retained {len(official['state_dict'])} tensors in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="local copy of the original segman_s_cityscapes.pth")
    parser.add_argument("--output", type=Path, default=ROOT / "checkpoints/pretrained/segman_s_cityscapes.pth")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.source is not None:
        extract_weights(args.source, args.output)
    elif not args.output.is_file():
        with tempfile.TemporaryDirectory(dir=args.output.parent, prefix="segman_raw_") as temp:
            raw = Path(temp) / "segman_s_cityscapes.pth"
            download(raw)
            extract_weights(raw, args.output)


if __name__ == "__main__":
    main()
