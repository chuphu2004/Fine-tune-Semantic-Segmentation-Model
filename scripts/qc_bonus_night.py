"""Automatic QC of the night part of the teammate's extra dataset (images/<stem>.jpg + label/<stem>_train_id.png).

python scripts/qc_bonus_night.py score     # slow, GPU, resumable: B2 confusion, brightness, dHash -> <out>/scores.jsonl
python scripts/qc_bonus_night.py pred      # GPU, resumable: B2 argmax PNGs -> <out>/b2_pred/ (input of fix_bonus_night)
python scripts/qc_bonus_night.py verdict   # fast: rules -> <out>/qc_verdict.csv + summary.md (thresholds are options)
Self-check: python tests/test_qc_bonus.py
"""
import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.synth_night import B2, DATA, H, W, append, brightness, jsonl  # noqa: E402
from src.constants import CLASS_NAMES  # noqa: E402
from src.datasets import read_ids  # noqa: E402
from src.utils import resolve  # noqa: E402

DATA_DIR = Path(r"F:\AI20k\work\data_bonus_20261210\data_bonus\toi")
OUT_DIR = Path(r"F:\AI20k\work\data_bonus_20261210\toi_qc")
SUFFIX = DATA["mask_suffix"]
# traffic light, traffic sign, person. rider/train/motorcycle/bicycle are not auto-checked: at night B2 gets IoU < 0.1 on them
# in ~25% of images even with good labels, and the BDD night calibration set had no image with >= 5000 px of them
TARGETS = (6, 7, 11)
SOURCE = re.compile(r"(phu_night|phu_dark|m33_p\d+|add_B\d+|acdc_night|nightcity|enrich_iddaw|enrich_nightcity)_")
REJECT = {"no_mask", "bad_image", "bad_mask", "dup", "leak", "not_night", "mask_mismatch", "empty_mask"}
CODES = ["no_mask", "bad_image", "bad_mask", "dup", "leak", "not_night", "bright", "mask_mismatch", "low_agree",
         "empty_mask", "ignore_high", "near_dup", "miss", "wrong"]
CSV_COLS = ["image", "source", "verdict", "reasons", "miou", "pacc", "gray", "ignore"]


def source_of(stem):
    m = SOURCE.match(stem)
    return m.group(1) if m else "other"


def dhash(img):
    """64-bit difference hash of a PIL image: gray 9x8, each pixel vs its right neighbour -> 16 hex chars."""
    g = np.asarray(img.convert("L").resize((9, 8), Image.BILINEAR), np.int16)
    return np.packbits((g[:, 1:] > g[:, :-1]).ravel()).tobytes().hex()


def to_arr(hexes):
    return np.array([int(h, 16) for h in hexes], np.uint64)


def dist(h, arr):
    """Hamming distance from hex hash h to every hash in the uint64 array arr."""
    x = arr ^ np.uint64(int(h, 16))
    return np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(1)


def corr(x, y):
    """Pearson correlation of two thumbnails (0 for a constant one)."""
    with np.errstate(all="ignore"):
        c = np.corrcoef(x, y)[0, 1]
    return 0.0 if np.isnan(c) else float(c)


def make_sky(data):
    """sky(name) -> mean gray (full res) of the sky pixels of a batch image (> 2% of the frame), else of its top 20% rows."""
    def sky(name):
        g = np.asarray(Image.open(data / "images" / name).convert("L"))
        s = np.array(Image.open(data / "label" / f"{name[:-4]}{SUFFIX}")) == 10
        return float(g[s].mean() if s.mean() > 0.02 else g[:H // 5].mean())
    return sky


def make_thumb(data):
    """thumb(kind, name) -> 32x18 gray thumbnail (flat float array) of a batch image or a BDD eval image, cached."""
    root, cache = resolve(DATA["data_root"]) / DATA["img_dir"], {}

    def thumb(kind, name):
        if (kind, name) not in cache:
            p = data / "images" / name if kind == "own" else root / "train" / f"{name}.jpg"
            if kind == "bdd" and not p.exists():
                p = root / "val" / f"{name}.jpg"
            cache[kind, name] = np.asarray(Image.open(p).convert("L").resize((32, 18), Image.BILINEAR), np.float64).ravel()
        return cache[kind, name]
    return thumb


def extra_masks(data):
    imgs = {p.stem for p in (data / "images").glob("*.jpg")}
    return sorted(p.name for p in (data / "label").glob(f"*{SUFFIX}") if p.name[:-len(SUFFIX)] not in imgs)


def check(img_p, mask_p):
    """Step-1 checks -> (errors, rgb array or None)."""
    errs, rgb = [], None
    try:
        im = Image.open(img_p)
        im.load()
        if im.mode != "RGB":
            errs.append(f"bad_image:mode_{im.mode}")
        elif im.size != (W, H):
            errs.append(f"bad_image:size_{im.size[0]}x{im.size[1]}")
        else:
            rgb = np.array(im)
    except Exception as e:
        errs.append(f"bad_image:{type(e).__name__}")
    if not mask_p.exists():
        return errs + ["no_mask"], rgb
    try:
        m = Image.open(mask_p)
        m.load()
        if m.mode != "L":
            errs.append(f"bad_mask:mode_{m.mode}")
        elif m.size != (W, H):
            errs.append(f"bad_mask:size_{m.size[0]}x{m.size[1]}")
        else:
            u = np.unique(np.array(m))
            bad = u[(u > 18) & (u != 255)]
            if bad.size:
                errs.append(f"bad_mask:values_{'_'.join(map(str, bad[:3]))}")
    except Exception as e:
        errs.append(f"bad_mask:{type(e).__name__}")
    return errs, rgb


def bdd_hashes(out):
    """dHash of every minival (images/train) and test (images/val) BDD image, cached in <out>."""
    cache = out / "bdd_eval_dhash.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    root = resolve(DATA["data_root"]) / DATA["img_dir"]
    hashes = {s: dhash(Image.open(root / d / f"{s}.jpg"))
              for name, d in (("minival", "train"), ("test", "val")) for s in read_ids(ROOT / f"splits/{name}.txt")}
    cache.write_text(json.dumps(hashes), encoding="utf-8")
    return hashes


def cmd_score(a):
    import torch
    from torchvision.io import ImageReadMode, read_image

    from src.evaluate import load_run, predict
    from src.metrics import confusion
    from src.transforms import build_transforms

    a.out.mkdir(parents=True, exist_ok=True)
    for m in extra_masks(a.data):
        print(f"WARNING mask without image: {m}")
    bdd_hashes(a.out)
    path = a.out / "scores.jsonl"
    done = {r["image"] for r in jsonl(path)}
    todo = [p for p in sorted((a.data / "images").glob("*.jpg")) if p.name not in done]
    print(f"{len(todo)} to score, {len(done)} already done", flush=True)
    if not todo:
        return
    cfg, model, _ = load_run(B2)
    tf = build_transforms(cfg)[1]
    for k, p in enumerate(todo):
        mask_p = a.data / "label" / f"{p.stem}{SUFFIX}"
        errs, rgb = check(p, mask_p)
        row = {"image": p.name, "source": source_of(p.stem), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
               "errors": errs}
        if not errs:
            mask = np.array(Image.open(mask_p))
            x, gt = tf(read_image(str(p), ImageReadMode.RGB), torch.from_numpy(mask))
            pred = predict(model, x[None].cuda(), gt.shape, cfg["hw"]["precision"]).argmax(1)[0]
            row.update(gray=brightness(rgb), dhash=dhash(Image.fromarray(rgb)), ignore=float((mask == 255).mean()),
                       conf=confusion(pred, gt.cuda()).cpu().numpy().astype(np.int64).tolist())
        append(path, row)
        if (k + 1) % 100 == 0:
            print(f"{k + 1}/{len(todo)}", flush=True)


def cmd_pred(a):
    """B2 argmax of every image (full res, trainIds) -> <out>/b2_pred/<stem>.png, for the mask fixes."""
    import torch
    from torchvision.io import ImageReadMode, read_image

    from src.evaluate import load_run, predict
    from src.transforms import build_transforms

    dst = a.out / "b2_pred"
    dst.mkdir(parents=True, exist_ok=True)
    todo = [p for p in sorted((a.data / "images").glob("*.jpg")) if not (dst / f"{p.stem}.png").exists()]
    print(f"{len(todo)} to predict", flush=True)
    if not todo:
        return
    cfg, model, _ = load_run(B2)
    tf = build_transforms(cfg)[1]
    dummy = torch.zeros((H, W), dtype=torch.uint8)
    for k, p in enumerate(todo):
        x, _ = tf(read_image(str(p), ImageReadMode.RGB), dummy)
        pred = predict(model, x[None].cuda(), (H, W), cfg["hw"]["precision"]).argmax(1)[0]
        Image.fromarray(pred.byte().cpu().numpy()).save(dst / f"{p.stem}.png")
        if (k + 1) % 200 == 0:
            print(f"{k + 1}/{len(todo)}", flush=True)


def iou_of(conf):
    """Per-class IoU and the mean over the classes present in the mask (None for an all-ignore mask)."""
    c = np.array(conf, np.float64)
    inter, rows_ = np.diag(c), c.sum(1)
    iou = inter / np.maximum(rows_ + c.sum(0) - inter, 1)
    return iou, (float(iou[rows_ > 0].mean()) if c.sum() > 0 else None)


def judge(rows, bdd, a, thumb, sky):
    """Score rows (any order) + BDD eval dHashes -> one dict per image: reasons list, verdict, metrics.
    dHash only picks candidates; leak / near_dup need the thumbnail correlation (thumb, see make_thumb) to confirm.
    sky(name) (see make_sky) is only called for images with gray >= dusk_gray."""
    rows = sorted(rows, key=lambda r: r["image"])
    first = {}
    for r in rows:
        first.setdefault(r["sha256"], r["image"])
    hashed = [r for r in rows if "dhash" in r]
    own = to_arr([r["dhash"] for r in hashed])
    bnames, barr = list(bdd), to_arr(bdd.values())
    by_src = {}
    for r in hashed:
        m = iou_of(r["conf"])[1]
        if m is not None:
            by_src.setdefault(r["source"], []).append(m)
    agree_cut = {s: np.percentile(v, a.agree_pct) for s, v in by_src.items()}  # within-source outliers = label suspects
    out = []
    for r in rows:
        reasons = list(r["errors"])
        if first[r["sha256"]] != r["image"]:
            reasons.append(f"dup:{first[r['sha256']]}")
        res = {"image": r["image"], "source": r["source"], "miou": None, "pacc": None, "gray": None, "ignore": None}
        if "dhash" in r:
            c = np.array(r["conf"], np.float64)
            res.update(gray=r["gray"], ignore=r["ignore"])
            d = dist(r["dhash"], barr)
            best = max([(corr(thumb("own", r["image"]), thumb("bdd", bnames[j])), bnames[j])
                        for j in np.flatnonzero(d <= a.leak_dist)], default=(0, ""))
            if best[0] >= a.leak_corr:
                reasons.append(f"leak:{best[1]}:{best[0]:.3f}")
            g = r["gray"]
            if g >= a.dusk_gray:  # a lit street makes the whole image bright at night: day needs a bright sky too
                sk = sky(r["image"])
                reasons.append(f"{'not_night' if g >= a.day_gray and sk >= a.day_sky else 'bright'}:{g:.1f}:{sk:.1f}")
            inter, rows_, cols = np.diag(c), c.sum(1), c.sum(0)
            iou, miou = iou_of(c)
            if miou is not None:
                res.update(miou=miou, pacc=float(inter.sum() / c.sum()))
                if res["pacc"] < a.reject_pacc:
                    reasons.append(f"mask_mismatch:{res['pacc']:.3f}")
                if res["miou"] < a.review_miou and res["miou"] < agree_cut[r["source"]]:
                    reasons.append(f"low_agree:{res['miou']:.3f}")
            if r["ignore"] > a.empty_ignore:
                reasons.append(f"empty_mask:{r['ignore']:.3f}")
            elif r["ignore"] > a.ignore_high:
                reasons.append(f"ignore_high:{r['ignore']:.3f}")
            d = dist(r["dhash"], own)
            d[[i for i, o in enumerate(hashed) if o["sha256"] == r["sha256"]]] = 99  # self and exact dups
            best = max([(corr(thumb("own", r["image"]), thumb("own", hashed[j]["image"])), hashed[j]["image"])
                        for j in np.flatnonzero(d <= a.dup_dist)], default=(0, ""))
            if best[0] >= a.dup_corr:
                reasons.append(f"near_dup:{best[1]}:{best[0]:.3f}")
            for k in TARGETS:
                name = CLASS_NAMES[k].replace(" ", "_")
                if rows_[k] == 0 and cols[k] >= a.min_px:
                    reasons.append(f"miss:{name}")
                if rows_[k] >= a.min_px and iou[k] < a.wrong_iou:
                    reasons.append(f"wrong:{name}")
        res["reasons"] = reasons
        res["verdict"] = ("reject" if any(x.split(":")[0] in REJECT for x in reasons)
                          else "review" if reasons else "pass")
        out.append(res)
    return out


def ratio(k, n):
    return f"{k}/{n} = {100 * k / n:.1f}%"


def med(v):
    return f"{np.median(v):.3f}" if v else "-"


def summary(res, extra, manifest, n_bdd):
    n, srcs = len(res), sorted({r["source"] for r in res})
    L = ["# Tóm tắt QC ảnh ban đêm (bonus)", "", f"Tổng số ảnh: {n}. Ảnh BDD minival+test dùng để kiểm tra rò rỉ: {n_bdd}.", "",
         "## 1. Theo nguồn", "", "| nguồn | số ảnh | pass | review | reject | median gray | median miou |",
         "|---|---|---|---|---|---|---|"]
    for s in srcs:
        g = [r for r in res if r["source"] == s]
        cnt = [sum(r["verdict"] == v for r in g) for v in ("pass", "review", "reject")]
        L.append(f"| {s} | {len(g)} | " + " | ".join(ratio(c, len(g)) for c in cnt) + " | "
                 + f"{med([r['gray'] for r in g if r['gray'] is not None])} | "
                 + f"{med([r['miou'] for r in g if r['miou'] is not None])} |")
    L += ["", "## 2. Theo mã lý do", "", "| mã | số ảnh dính | ví dụ |", "|---|---|---|"]
    for c in CODES:
        hit = [r["image"] for r in res if any(x.split(":")[0] == c for x in r["reasons"])]
        if hit:
            L.append(f"| {c} | {ratio(len(hit), n)} | {', '.join(hit[:3])} |")
    L += ["", "## 3. Phân bố miou / pacc (p5 / p25 / median) theo nguồn", "",
          "| nguồn | miou p5 / p25 / median | pacc p5 / p25 / median |", "|---|---|---|"]
    for s in srcs:
        cells = []
        for key in ("miou", "pacc"):
            v = [r[key] for r in res if r["source"] == s and r[key] is not None]
            cells.append(" / ".join(f"{x:.3f}" for x in np.percentile(v, [5, 25, 50])) + f" (n={len(v)})" if v else "-")
        L.append(f"| {s} | {cells[0]} | {cells[1]} |")
    outside = sum(r["source"] in ("nightcity", "acdc_night", "enrich_iddaw", "enrich_nightcity") for r in res)
    L += ["", "## 4. Ghi chú cấp lô", ""]
    L.append("- Có `data_manifest.csv`." if manifest else
             "- Zip KHÔNG có `data_manifest.csv` (guideline §0.4 mục 5): lỗi `thieu_nguon` mức nặng cho ảnh của Thư.")
    L.append(f"- {ratio(outside, n)} ảnh nguồn ngoài (`nightcity_*`, `acdc_*`, `enrich_*`) không theo mẫu tên `add_<batch>_<nnnn>`.")
    L.append("- 4 class mục tiêu rider / train / motorcycle / bicycle KHÔNG được kiểm tự động (B2 ban đêm không đủ tin cậy): "
             "cần xem mắt.")
    L.append("- Cần ghi license NightCity / ACDC / IDD-AW (các nguồn ngoài).")
    L.append(f"- Mask thừa không có ảnh: {len(extra)}" + (f" ({', '.join(extra[:10])})" if extra else "") + ".")
    return "\n".join(L) + "\n"


def cmd_verdict(a):
    rows = jsonl(a.out / "scores.jsonl")
    bdd = bdd_hashes(a.out)
    res = judge(rows, bdd, a, make_thumb(a.data), make_sky(a.data))
    with (a.out / "qc_verdict.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_COLS)
        for r in res:
            f3 = lambda v, p=3: "" if v is None else f"{v:.{p}f}"  # noqa: E731
            w.writerow([r["image"], r["source"], r["verdict"], ";".join(r["reasons"]), f3(r["miou"]), f3(r["pacc"]),
                        f3(r["gray"], 1), f3(r["ignore"])])
    manifest = any(a.data.parent.rglob("data_manifest.csv"))
    (a.out / "summary.md").write_text(summary(res, extra_masks(a.data), manifest, len(bdd)), encoding="utf-8")
    print({v: sum(r["verdict"] == v for r in res) for v in ("pass", "review", "reject")}, "of", len(res))


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["score", "pred", "verdict"])
    p.add_argument("--data", type=Path, default=DATA_DIR)
    p.add_argument("--out", type=Path, default=OUT_DIR)
    p.add_argument("--leak-dist", type=int, default=10, help="dHash hamming <= this: candidate for the correlation check")
    p.add_argument("--leak-corr", type=float, default=0.90)
    p.add_argument("--day-gray", type=float, default=80)
    p.add_argument("--day-sky", type=float, default=110)
    p.add_argument("--empty-ignore", type=float, default=0.90)
    p.add_argument("--dusk-gray", type=float, default=70)
    p.add_argument("--reject-pacc", type=float, default=0.35)
    p.add_argument("--review-miou", type=float, default=0.36)
    p.add_argument("--agree-pct", type=float, default=10, help="low_agree also needs miou below this percentile of its source")
    p.add_argument("--ignore-high", type=float, default=0.80)
    p.add_argument("--dup-dist", type=int, default=10)
    p.add_argument("--dup-corr", type=float, default=0.95)
    p.add_argument("--wrong-iou", type=float, default=0.10)
    p.add_argument("--min-px", type=int, default=5000)
    return p.parse_args(argv)


if __name__ == "__main__":
    a = parse()
    globals()[f"cmd_{a.step}"](a)
