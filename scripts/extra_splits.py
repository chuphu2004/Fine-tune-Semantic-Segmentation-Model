"""Extra train lists for the bonus-data ablations (configs/queue/*.yaml), written to splits/extra/:

- bonus_realnight.txt: real night images among the 1199 `pending_split_after_qc_sync` rows of
  data_bn_fn1/metadata_train_val.csv (they live in data_bonus/toi). AI-generated sources are dropped. To keep
  bonus_val/bonus_test clean, an image is dropped when its recording group also appears in data_bn_fn1/{val,test}:
  same NightCity city (case-insensitive, incl. enrich_nightcity_val_<city>), same ACDC GoPro recording
  (GOPR0376 = GP010376 = GP020376: last 4 digits), same IDD-AW sequence; or when QC flagged it near-duplicate of a
  val/test image.
- bonus_train_no_mapillary.txt: data_bn_fn1/train without the mapillary_* images.
- bonus_train_no_synth.txt: data_bn_fn1/train without the generated images (SYNTH prefixes).

Run: python scripts/extra_splits.py
"""
import csv
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BN = ROOT / "data_bn_fn1"
OUT = ROOT / "splits" / "extra"
# generated images in data_bn_fn1/train: SDXL night img2img sets of scripts/synth_night.py (phu_night, phu_dark =
# black-sky set) and the M33 text-to-image set (m33)
SYNTH = ("phu_dark", "phu_night", "m33")


def group(stem):
    """Recording group shared by frames of one drive, or None for sources without one."""
    if m := re.match(r"acdc_[a-z]+_(G\w+?)_frame", stem):
        return "acdc:" + m.group(1)[-4:]
    if m := re.match(r"(?:enrich_)?nightcity(?:_val)?_([A-Za-z]+)_", stem):
        return "nightcity:" + m.group(1).lower()
    if m := re.match(r"enrich_iddaw_(train|val)_(\d+)_", stem):
        return f"iddaw:{m.group(1)}_{m.group(2)}"
    return None


def eval_stems():
    return {Path(p["image"]).stem for s in ("val", "test")
            for p in json.loads((BN / s / "manifest.json").read_text(encoding="utf-8"))["pairs"]}


def realnight(rows, held_out):
    held_groups = {g for s in held_out if (g := group(s))}
    keep, why = [], Counter()
    for r in rows:
        if r["train_val_status"] != "pending_split_after_qc_sync":
            continue
        s, g = r["image_id"], group(r["image_id"])
        near = {n.split(":")[0].removesuffix(".jpg") for n in r["qc_near_duplicate"].split("|") if n}
        reason = ("not_real" if g is None else "group_in_val_test" if g in held_groups
                  else "near_dup_val_test" if near & held_out else None)
        why[reason or "kept:" + g.split(":")[0]] += 1
        if not reason:
            keep.append(s)
    return sorted(keep), why


def main():
    rows = list(csv.DictReader(open(BN / "metadata_train_val.csv", encoding="utf-8-sig")))
    held_out = eval_stems()
    night, why = realnight(rows, held_out)
    assert not set(night) & held_out and not {group(s) for s in night} & {group(s) for s in held_out}
    for s in night:  # exists where the queue config points (data_bonus/toi)
        assert (ROOT / "data_bonus/toi/images" / f"{s}.jpg").exists(), s
    train = sorted(p.stem for p in (BN / "train/images").glob("*.jpg"))
    no_map = [s for s in train if not s.startswith("mapillary_")]
    no_synth = [s for s in train if not s.startswith(SYNTH)]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "bonus_realnight.txt").write_text("\n".join(night) + "\n", encoding="utf-8")
    (OUT / "bonus_train_no_mapillary.txt").write_text("\n".join(no_map) + "\n", encoding="utf-8")
    (OUT / "bonus_train_no_synth.txt").write_text("\n".join(no_synth) + "\n", encoding="utf-8")
    print(f"bonus_realnight.txt: {len(night)} images | {dict(sorted(why.items()))}")
    print(f"bonus_train_no_mapillary.txt: {len(no_map)} of {len(train)} (dropped {len(train) - len(no_map)} mapillary)")
    print(f"bonus_train_no_synth.txt: {len(no_synth)} of {len(train)} (dropped {len(train) - len(no_synth)} {SYNTH})")


if __name__ == "__main__":
    main()
