"""Runs INSIDE the local CVAT nuclio container nuclio-nuclio-sam3-autolabel (it has sam3 + torch cu128 + GPU), called by
scripts/synth_t2i.py sam3. SAM 3 text prompts on every image of <src>; one npz per image in <dst> with labels, scores and
bit-packed masks (N, H, ceil(W/8)). Resumes: images with an npz are skipped.

python /tmp/m33/sam3_in_container.py <src> <dst> '<cfg json: prompts, thresholds, default_threshold>'
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, "/opt/nuclio")
import core  # noqa: E402  the function's own loader + text-prompt detector

src, dst, cfg = Path(sys.argv[1]), Path(sys.argv[2]), json.loads(sys.argv[3])
dst.mkdir(parents=True, exist_ok=True)
proc = core.load_processor(Path("/autolabel/weights/sam3.pt"))
for f in sorted(src.glob("*.jpg")):
    out = dst / f"{f.stem}.npz"
    if out.exists():
        continue
    img = Image.open(f).convert("RGB")
    dets = core.detect(proc, img, list(cfg["prompts"]), cfg)
    masks = np.stack([d[2] for d in dets]) if dets else np.zeros((0, img.height, img.width), bool)
    np.savez_compressed(out, labels=np.array([d[0] for d in dets], dtype=str),
                        scores=np.array([d[1] for d in dets], np.float32), masks=np.packbits(masks, axis=-1))
    print(f.stem, len(dets), flush=True)
