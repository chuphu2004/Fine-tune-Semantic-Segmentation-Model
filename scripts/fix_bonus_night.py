"""Automatic mask fixes for the night part of the teammate's extra dataset (after qc_bonus_night.py score/pred/verdict).

python scripts/fix_bonus_night.py [--base DIR] [--data DIR] [--qc DIR] [--out DIR]
  rules, in order, each on the result of the previous one (rejected images are skipped):
  rail  (SAM 3 rail masks, non-real sources): road / sidewalk / terrain under a railway -> ignore
  glare (add_B*): bright "vegetation" that B2 does not call vegetation (lamp glare) -> B2 label or ignore
  gap   (acdc_night, add_B*): thin / small / isolated ignore regions -> nearest class (B2 label if about as near)
  -> <out>/label/<stem>_train_id.png (changed images only) + <out>/fix_log.csv + a summary table
Self-check: python tests/test_fix_bonus.py
"""
import argparse
import csv
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.qc_bonus_night import DATA_DIR, OUT_DIR, SUFFIX  # noqa: E402
from scripts.synth_night import H, W  # noqa: E402

REAL = {"acdc_night", "nightcity", "enrich_iddaw", "enrich_nightcity"}  # human labels: never auto-rail / auto-glare
RAIL_SCORE, RAIL_MIN_PX, RAIL_CLOSE = 0.3, 5000, 25
RAIL_FIX = (0, 1, 9)  # road, sidewalk, terrain
GLARE_GRAY, GLARE_DILATE = 60, 15
GLARE_KEEP = (0, 1, 2, 3, 4, 5, 9, 10)  # classes taken from B2 inside glare
GAP_R, GAP_AREA, GAP_SLACK, VEG = 30, 15000, 8, 8
RULES = ("rail", "glare", "gap")
LOG_COLS = ["image", "source", "rail_px", "glare_px", "gap_px", "ignore_before", "ignore_after"]


def ellipse(n):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))


def fix_rail(m, rail):
    """rail: bool (H, W), OR of the SAM 3 rail masks. Road / sidewalk / terrain under the closed rail -> 255."""
    if rail.sum() < RAIL_MIN_PX:
        return m
    rail = cv2.morphologyEx(rail.astype(np.uint8), cv2.MORPH_CLOSE, ellipse(RAIL_CLOSE)).astype(bool)
    out = m.copy()
    out[rail & np.isin(m, RAIL_FIX)] = 255
    return out


def fix_glare(m, p, g):
    """Bright vegetation that B2 does not call vegetation (+ its 15 px neighbourhood of such vegetation) -> p or 255."""
    veg = (m == VEG) & (p != VEG)
    g0 = veg & (g >= GLARE_GRAY)
    G = g0 | (veg & cv2.dilate(g0.astype(np.uint8), ellipse(GLARE_DILATE)).astype(bool))
    out = m.copy()
    out[G] = np.where(np.isin(p, GLARE_KEEP), p, 255)[G]
    return out


def fill_gaps(m, p, g, keep):
    """Fill thin / small / isolated ignore regions with the nearest class (B2's label p if about as near).
    keep: bool, pixels that stay ignore. A fill that would be bright vegetation stays ignore."""
    ign = m == 255
    classes = np.unique(m[~ign])
    if not ign.any() or classes.size == 0:
        return m
    thick = cv2.morphologyEx(ign.astype(np.uint8), cv2.MORPH_OPEN, ellipse(2 * GAP_R + 1))
    n, lab, st, _ = cv2.connectedComponentsWithStats(thick, connectivity=8)
    small = np.zeros(n, bool)  # components not touching the bottom row: a gap there is not a road-side blob (e.g. the ego car)
    small[1:] = (st[1:, cv2.CC_STAT_AREA] < GAP_AREA) & (st[1:, cv2.CC_STAT_TOP] + st[1:, cv2.CC_STAT_HEIGHT] < m.shape[0])
    thin = ign & (~thick.astype(bool) | small[lab]) & ~keep
    d = np.stack([cv2.distanceTransform((m != k).astype(np.uint8), cv2.DIST_L2, 5) for k in classes])
    near, dmin = classes[d.argmin(0)], d.min(0)
    idx = np.full(256, -1)
    idx[classes] = np.arange(classes.size)
    pi = idx[p]
    dp = np.where(pi >= 0, np.take_along_axis(d, np.maximum(pi, 0)[None], 0)[0], np.inf)
    fill = np.where(dp <= dmin + GAP_SLACK, p, near).astype(np.uint8)
    fill[(g >= GLARE_GRAY) & (fill == VEG)] = 255
    out = m.copy()
    out[thin] = fill[thin]
    return out


def check_mask(m):
    assert m.dtype == np.uint8 and m.shape == (H, W) and ((m <= 18) | (m == 255)).all(), "invalid mask"


def fix_image(m0, p, g, rail, source):
    """-> (fixed mask, [rail_px, glare_px, gap_px])."""
    m, px = m0, []
    if rail is not None and source not in REAL:
        m = fix_rail(m, rail)
    px.append(int((m != m0).sum()))
    m1 = m
    if re.fullmatch(r"add_B\d+", source):
        m = fix_glare(m, p, g)
    px.append(int((m != m1).sum()))
    m2 = m
    if source == "acdc_night" or re.fullmatch(r"add_B\d+", source):
        m = fill_gaps(m, p, g, (m == 255) & (m0 != 255))
    px.append(int((m != m2).sum()))
    return m, px


def load_rail(z):
    s = z["scores"] >= RAIL_SCORE
    if not s.any():
        return None
    return np.unpackbits(z["masks"][s], axis=-1)[..., :W].astype(bool).any(0)


def main(a):
    with (a.qc / "qc_verdict.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    todo = [r for r in rows if r["verdict"] != "reject"]
    (a.out / "label").mkdir(parents=True, exist_ok=True)
    stats, log = {}, []
    for k, r in enumerate(todo):
        stem, src = Path(r["image"]).stem, r["source"]
        base = a.base / f"{stem}{SUFFIX}"
        assert base.exists(), f"missing base mask {base}"
        m0 = np.array(Image.open(base))
        check_mask(m0)
        rails = a.qc / "sam3_rail" / f"{stem}.npz"
        rail = None
        if rails.exists() and src not in REAL:
            with np.load(rails) as z:
                rail = load_rail(z)
        m, px = m0, [0, 0, 0]
        if rail is not None or re.fullmatch(r"add_B\d+", src) or src == "acdc_night":
            p = np.array(Image.open(a.qc / "b2_pred" / f"{stem}.png"))
            img = cv2.imread(str(a.data / "images" / r["image"]))
            assert img is not None and p.shape == m0.shape == img.shape[:2], f"bad image / b2_pred for {stem}"
            m, px = fix_image(m0, p, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), rail, src)
        if (m != m0).any():
            check_mask(m)
            Image.fromarray(m, "L").save(a.out / "label" / f"{stem}{SUFFIX}")
        log.append([r["image"], src, *px, f"{(m0 == 255).mean():.4f}", f"{(m == 255).mean():.4f}"])
        for name, v in zip(RULES, px):
            s = stats.setdefault(src, {n: [0, 0] for n in RULES})[name]
            s[0] += v > 0
            s[1] += v
        if (k + 1) % 200 == 0:
            print(f"{k + 1}/{len(todo)}", flush=True)
    with (a.out / "fix_log.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(LOG_COLS)
        w.writerows(log)
    print(f"{len(todo)} images ({len(rows) - len(todo)} rejected skipped); changed: {sum(any(l[2:5]) for l in log)}")
    print("source".ljust(18) + "".join(f"{n + ' imgs':>12}{n + ' px':>14}" for n in RULES))
    for src in sorted(stats):
        print(src.ljust(18) + "".join(f"{stats[src][n][0]:>12}{stats[src][n][1]:>14}" for n in RULES))


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=DATA_DIR)
    p.add_argument("--qc", type=Path, default=OUT_DIR)
    p.add_argument("--base", type=Path, help="current masks (default <qc>/cvat_current)")
    p.add_argument("--out", type=Path, help="default <qc>/fixed")
    a = p.parse_args(argv)
    a.base, a.out = a.base or a.qc / "cvat_current", a.out or a.qc / "fixed"
    return a


if __name__ == "__main__":
    main(parse())
