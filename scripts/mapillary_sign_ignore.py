"""data_bn_fn1/train mapillary_* images with their traffic sign pixels set to ignore (255), for the queue entry
PHUBNREALMSI (configs/queue/bonus_20261212.yaml). Output data_derived/mapillary_sign_ignore/{images,label}
(local only, regenerate with this script).

Why: PHUBNNOMAP showed Mapillary labels signs denser than BDD (sign backs/frames too): training on them costs BDD
traffic sign precision, while dropping the images also drops their person/rider/wall help. Ignoring only the sign
pixels keeps the rest. Images are hard links (copies when linking fails).

Run: python scripts/mapillary_sign_ignore.py
"""
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.constants import CLASS_NAMES, IGNORE  # noqa: E402

SRC = ROOT / "data_bn_fn1" / "train"
OUT = ROOT / "data_derived" / "mapillary_sign_ignore"
SUFFIX = "_train_id.png"  # configs/data.yaml mask_suffix
SIGN = CLASS_NAMES.index("traffic sign")


def main():
    stems = sorted(p.stem for p in (SRC / "images").glob("mapillary_*.jpg"))
    assert stems, f"no mapillary images in {SRC / 'images'}"
    for d in ("images", "label"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    n_sign = n_all = 0
    for s in stems:
        img = OUT / "images" / f"{s}.jpg"
        if not img.exists():
            try:
                os.link(SRC / "images" / f"{s}.jpg", img)
            except OSError:
                shutil.copy2(SRC / "images" / f"{s}.jpg", img)
        mask = np.array(Image.open(SRC / "label" / f"{s}{SUFFIX}"))
        sign = mask == SIGN
        n_sign, n_all = n_sign + int(sign.sum()), n_all + int((mask != IGNORE).sum())
        mask[sign] = IGNORE
        Image.fromarray(mask).save(OUT / "label" / f"{s}{SUFFIX}")
        assert not (np.array(Image.open(OUT / "label" / f"{s}{SUFFIX}")) == SIGN).any()
    print(f"{len(stems)} mapillary images -> {OUT}: {n_sign} sign pixels ({100 * n_sign / n_all:.2f}% of labeled) "
          f"set to {IGNORE}")


if __name__ == "__main__":
    main()
