"""Synthetic night images with BDD100K masks (docs/superpowers/specs/2026-12-08-night-synth-design.md).

A day image from our half of splits/train.txt gets 1-3 two-wheeler clusters (rider/motorcycle/bicycle) pasted from
other images of the same half, then SDXL + ControlNet canny (img2img) repaints it as night. The pasted mask is the
label: canny keeps the geometry. Every step resumes (finished items are skipped). Outputs go to synth_night/.

python scripts/synth_night.py split            # sources_phu.txt / sources_partner.txt
python scripts/synth_night.py select           # phu/base.txt: day images ranked by two-wheelers, lights+signs
python scripts/synth_night.py bank             # phu/bank/: two-wheeler clusters with their masks
python scripts/synth_night.py paste --n 550    # phu/day/, phu/mask/
python scripts/synth_night.py night --n 10     # phu/night/ (SDXL, GPU)
python scripts/synth_night.py sheet --stage night --n 10
python scripts/synth_night.py qc               # B2 mIoU vs mask + brightness
python scripts/synth_night.py export --keep 500
Second set, darker night on the next base images: paste/night/qc/sheet/export with --set phu_dark.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.constants import PALETTE  # noqa: E402
from src.datasets import read_ids  # noqa: E402
from src.utils import load_yaml, resolve  # noqa: E402

OUT = ROOT / "synth_night"
SHARED = OUT / "phu"  # base.txt and the cluster bank, used by every set
ME = SHARED  # output set, switched by --set
DATA = load_yaml(ROOT / "configs/data.yaml")
IMG_DIR = resolve(DATA["data_root"]) / DATA["img_dir"] / "train"
MASK_DIR = resolve(DATA["data_root"]) / DATA["mask_dir"] / "train"
SUFFIX = DATA["mask_suffix"]
H, W = DATA["orig_size"]
HORIZON = int(0.45 * H)  # shortcut: fixed horizon row for BDD's dashcam; per-image estimate if scales look wrong
PAD = -H % 32  # SDXL wants H % 32 == 0: reflect-pad the bottom, crop it off after
ROAD, LIGHT, SIGN, VEG, SKY = 0, 6, 7, 8, 10
TWO = (12, 17, 18)  # rider, motorcycle, bicycle
BLOCK = tuple(range(11, 19))  # person .. bicycle: a paste may cover at most 20% of these
OCCLUDERS = (11, 13, 14, 15, 16)  # person, car, truck, bus, train
SDXL = ("stabilityai/stable-diffusion-xl-base-1.0", "462165984030d82259a11f4367a4eed129e94a7b")
CN = ("diffusers/controlnet-canny-sdxl-1.0-mid", "4d3e948836782759082d16985b139cfcae06109d")
B2 = "segformer_b2__gpu_12g__PHU"
SCENES = ("city street lit by orange sodium street lights",
          "wet asphalt after rain reflecting the street lights",
          "dim suburban road with sparse street lamps",
          "downtown street with illuminated shop signs")
PROMPT = ("dashcam photo at night, {}, car headlights and red taillights, glowing traffic lights, dark night sky, "
          "realistic photo")
NEGATIVE = ("daylight, sunlight, sun, blue sky, daytime, cartoon, illustration, painting, 3d render, blurry, text, "
            "watermark, deformed")
PROMPT_DARK = ("dashcam photo at night, pitch black night sky, {}, street lamps switched on, bright car headlights with "
               "glare and red taillights, glowing traffic lights, high contrast, high ISO noise, realistic photo")
NEGATIVE_DARK = NEGATIVE + ", dusk, twilight, blue hour, sunset, evening sky, overexposed"
PAL = np.zeros((256, 3), np.uint8)
PAL[:len(PALETTE)] = PALETTE


def split_ids(ids):
    """Fixed 50/50 split of the train ids by sha1 parity -> (phu, partner), original order kept."""
    phu = [i for i in ids if int(hashlib.sha1(i.encode()).hexdigest(), 16) % 2 == 0]
    mine = set(phu)
    return phu, [i for i in ids if i not in mine]


def foot_scale(y_new, y_orig, horizon):
    """Ground-plane scale: apparent size grows linearly with the foot's distance below the horizon."""
    return (y_new - horizon) / (y_orig - horizon)


def paste(img, mask, rgb, cls, sel, top, left):
    """Copies of img/mask with the sel pixels of the crop (rgb, cls) written at (top, left)."""
    img, mask = img.copy(), mask.copy()
    h, w = sel.shape
    img[top:top + h, left:left + w][sel] = rgb[sel]
    mask[top:top + h, left:left + w][sel] = cls[sel]
    return img, mask


def seed_of(s):
    return int(hashlib.sha1(s.encode()).hexdigest()[:8], 16)


def load_img(i):
    return np.array(Image.open(IMG_DIR / f"{i}.jpg").convert("RGB"))


def load_mask(i):
    return np.array(Image.open(MASK_DIR / f"{i}{SUFFIX}"))


def brightness(img):
    """Mean gray of a 160x90 thumbnail: day >= 80, night < 70 for BDD."""
    return float(np.asarray(Image.fromarray(img).convert("L").resize((160, 90))).mean())


def jsonl(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s] if path.exists() else []


def append(path, row):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def darken(img):
    """Night-like start for img2img: at strength 0.65 SDXL keeps the init colours, so a day init stays day."""
    return (np.clip((img / 255.0) ** 2.2 * 0.5 * np.array([0.85, 0.9, 1.1]), 0, 1) * 255).astype(np.uint8)


def darken_black_sky(img, mask):
    """phu_dark set. Real BDD night sky is near black and warm (median RGB 18,16,15); the phu set came out as blue dusk
    (54,79,117). Sky seen through leaves is labelled vegetation, so bright vegetation pixels count as sky."""
    lin = (img / 255.0) ** 2.2
    sky = ((mask == SKY) | ((mask == VEG) & (lin.mean(-1) > 0.35))).astype(np.uint8)
    sky = cv2.dilate(sky, np.ones((9, 9), np.uint8))  # cover the bright rim of roofs and trees: no halo
    sky = cv2.GaussianBlur(sky.astype(np.float32), (7, 7), 0)[..., None]
    x = lin * 0.6 * np.array([1.0, 0.92, 0.82]) * (1 - sky) + np.array([0.05, 0.045, 0.04]) * sky
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


def fit(a, w, h, flip, resample):
    out = np.array(Image.fromarray(a).resize((w, h), resample))
    return out[:, ::-1] if flip else out


def cmd_split(a):
    phu, partner = split_ids(read_ids(ROOT / "splits/train.txt"))
    held = set(read_ids(ROOT / "splits/minival.txt")) | set(read_ids(ROOT / "splits/test.txt"))
    assert not (set(phu) | set(partner)) & held
    OUT.mkdir(exist_ok=True)
    (OUT / "sources_phu.txt").write_text("\n".join(phu) + "\n", encoding="utf-8")
    (OUT / "sources_partner.txt").write_text("\n".join(partner) + "\n", encoding="utf-8")
    print(f"phu {len(phu)} / partner {len(partner)}")


def cmd_select(a):
    rows = []
    for i in read_ids(OUT / "sources_phu.txt"):
        mask = load_mask(i)
        n = np.bincount(mask.ravel(), minlength=256)
        if n[ROAD] < 0.15 * mask.size or brightness(load_img(i)) < 80:
            continue
        areas = np.concatenate([cv2.connectedComponentsWithStats((mask == c).astype(np.uint8), connectivity=8)[2][1:, 4]
                                for c in (LIGHT, SIGN)])
        if areas.size and areas.max() > 15000:  # BDD label error: whole trees / sky / facades tagged light or sign
            continue
        rows.append((bool(max(n[c] for c in TWO) > 200), int((areas >= 50).sum()), i))
    rows.sort(key=lambda r: (not r[0], -r[1]))  # two-wheelers first, then most light + sign objects
    SHARED.mkdir(parents=True, exist_ok=True)
    (SHARED / "base.txt").write_text("".join(r[2] + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} day images with road >= 15%, {sum(r[0] for r in rows)} already with two-wheelers")


def cmd_bank(a):
    d = SHARED / "bank"
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in read_ids(OUT / "sources_phu.txt"):
        mask = load_mask(i)
        two = np.isin(mask, TWO)
        if two.sum() < 1500:
            continue
        img = None
        n, lab, stats, _ = cv2.connectedComponentsWithStats(two.astype(np.uint8), connectivity=8)
        for k in range(1, n):
            x, y, w, h, area = (int(v) for v in stats[k])
            if area < 1500 or x == 0 or y == 0 or x + w == W or y + h == H or area < 0.3 * w * h or h < 40:
                continue
            c = lab == k
            ring = cv2.dilate(c.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) & ~c
            # rider-only fragments (vehicle hidden) and clusters cut by a person/car in front look broken when pasted
            if np.isin(mask[c], (17, 18)).mean() < 0.25 or np.isin(mask[ring], OCCLUDERS).mean() > 0.15:
                continue
            img = load_img(i) if img is None else img
            bid = f"{i}_{k}"
            np.savez_compressed(d / f"{bid}.npz", rgb=img[y:y + h, x:x + w], cls=mask[y:y + h, x:x + w],
                                sel=lab[y:y + h, x:x + w] == k)
            rows.append({"bank_id": bid, "src": i, "bbox": [x, y, w, h], "area": area})
    (SHARED / "bank.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} clusters from {len({r['src'] for r in rows})} images")


def place(e, ys, xs, occupied, rng, tries=50):
    """One placement of bank entry e with its foot on a road pixel, or None."""
    x0, y0, w, h = e["bbox"]
    if not 0.5 <= h / max(y0 + h - HORIZON, 1) <= 2:  # [0.4, 2.5] tried 12-09: giant/floating pastes come back
        return None
    z = np.load(SHARED / "bank" / f"{e['bank_id']}.npz")
    for _ in range(tries):
        j = rng.integers(len(ys))
        y, x = int(ys[j]), int(xs[j])
        s = foot_scale(y, y0 + h, HORIZON)
        nh, nw = round(h * s), round(w * s)
        top, left = y - nh, x - nw // 2
        if not 0.5 <= s <= 2 or top < 0 or left < 0 or left + nw > W or min(nh, nw) < 8:
            continue
        flip = bool(rng.random() < 0.5)
        sel = fit(z["sel"].astype(np.uint8), nw, nh, flip, Image.NEAREST) > 0
        if occupied[top:y, left:left + nw][sel].mean() > 0.2:
            continue
        occupied[top:y, left:left + nw] |= sel
        return {"bank_id": e["bank_id"], "src": e["src"], "x": x, "y": y, "top": top, "left": left,
                "scale": round(s, 3), "flip": flip, "rgb": fit(z["rgb"], nw, nh, flip, Image.BILINEAR),
                "cls": fit(z["cls"], nw, nh, flip, Image.NEAREST), "sel": sel}
    return None


def other_sets():
    """Base ids used by the other output sets: each set gets its own day images."""
    return {r["id"] for d in OUT.iterdir() if d.is_dir() and d != ME for r in jsonl(d / "paste.jsonl")}


def cmd_paste(a):
    rejected = set(read_ids(SHARED / "bank_reject.txt")) if (SHARED / "bank_reject.txt").exists() else set()
    bank = [e for e in jsonl(SHARED / "bank.jsonl") if e["bank_id"] not in rejected]  # reviewed on a cluster sheet
    done = {r["id"] for r in jsonl(ME / "paste.jsonl")}
    (ME / "day").mkdir(parents=True, exist_ok=True)
    (ME / "mask").mkdir(exist_ok=True)
    used = other_sets()
    for i in [i for i in read_ids(SHARED / "base.txt") if i not in used][:a.n]:
        if i in done:
            continue
        rng = np.random.default_rng(seed_of(i))
        img, mask = load_img(i), load_mask(i)
        ys, xs = np.nonzero(mask[HORIZON + 10:] == ROAD)
        ys += HORIZON + 10
        occupied = np.isin(mask, BLOCK)
        pool = [e for e in bank if e["src"] != i]
        chosen = [p for j in rng.choice(len(pool), size=int(rng.integers(1, 4)), replace=False)
                  if (p := place(pool[j], ys, xs, occupied, rng))]
        if not chosen:  # those picks did not fit this road: try the others until one does
            chosen = next(([p] for j in rng.permutation(len(pool)) if (p := place(pool[j], ys, xs, occupied, rng))), [])
        for p in sorted(chosen, key=lambda p: p["y"]):  # far first, near ones cover them
            img, mask = paste(img, mask, p.pop("rgb"), p.pop("cls"), p.pop("sel"), p["top"], p["left"])
        Image.fromarray(img).save(ME / "day" / f"{i}.jpg", quality=95)
        Image.fromarray(mask).save(ME / "mask" / f"{i}.png")
        append(ME / "paste.jsonl", {"id": i, "pastes": chosen})
    rows = jsonl(ME / "paste.jsonl")
    print(f"{len(rows)} pasted images, {sum(len(r['pastes']) for r in rows)} clusters")


def cmd_night(a):
    os.environ.setdefault("HF_HOME", r"F:\AI20k\_models\huggingface")
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from diffusers import ControlNetModel, StableDiffusionXLControlNetImg2ImgPipeline

    cn = ControlNetModel.from_pretrained(CN[0], revision=CN[1], variant="fp16", torch_dtype=torch.float16)
    pipe = StableDiffusionXLControlNetImg2ImgPipeline.from_pretrained(
        SDXL[0], revision=SDXL[1], controlnet=cn, variant="fp16", torch_dtype=torch.float16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    done = {r["id"] for r in jsonl(ME / "night.jsonl")}
    dark = ME.name == "phu_dark"
    init_note = ("black sky: gamma 2.2, x0.6, rgb x(1.0, 0.92, 0.82), sky+bright vegetation -> rgb (0.05, 0.045, 0.04), "
                 "no canny in sky" if dark else "darken: gamma 2.2, x0.5, rgb x(0.85, 0.9, 1.1)")
    (ME / "night").mkdir(exist_ok=True)
    for r in jsonl(ME / "paste.jsonl")[:a.n]:
        i = r["id"]
        if i in done:
            continue
        t = time.time()
        day = np.pad(np.array(Image.open(ME / "day" / f"{i}.jpg")), ((0, PAD), (0, 0), (0, 0)), mode="reflect")
        edges = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(day, cv2.COLOR_RGB2GRAY), (5, 5), 0), *a.canny)
        seed = seed_of(i)
        if dark:
            mask = np.pad(np.array(Image.open(ME / "mask" / f"{i}.png")), ((0, PAD), (0, 0)), mode="reflect")
            edges[mask == SKY] = 0  # clouds would come back as a lit sky
            init, prompt, negative = darken_black_sky(day, mask), PROMPT_DARK, NEGATIVE_DARK
        else:
            init, prompt, negative = darken(day), PROMPT, NEGATIVE
        prompt = prompt.format(SCENES[seed % len(SCENES)])
        out = pipe(prompt, negative_prompt=negative, image=Image.fromarray(init),  # edges from the day image
                   control_image=Image.fromarray(np.stack([edges] * 3, -1)), strength=a.strength,
                   controlnet_conditioning_scale=a.cond, num_inference_steps=a.steps, guidance_scale=a.guidance,
                   generator=torch.Generator("cpu").manual_seed(seed)).images[0]
        night = np.array(out)[:H]
        assert night.shape == (H, W, 3), night.shape
        Image.fromarray(night).save(ME / "night" / f"{i}.jpg", quality=95)
        sec = round(time.time() - t, 1)
        append(ME / "night.jsonl", {"id": i, "prompt": prompt, "negative": negative, "seed": seed,
                                    "strength": a.strength, "cond": a.cond, "steps": a.steps, "guidance": a.guidance,
                                    "canny": a.canny, "init": init_note,
                                    "sdxl": SDXL, "controlnet": CN, "sec": sec})
        print(i, f"{sec}s", flush=True)


def cmd_qc(a):
    import torch
    from torchvision.io import ImageReadMode, read_image

    from src.evaluate import load_run, predict
    from src.metrics import confusion
    from src.transforms import build_transforms

    cfg, model, _ = load_run(B2)
    tf = build_transforms(cfg)[1]
    done = {r["id"] for r in jsonl(ME / "qc.jsonl")}
    for r in jsonl(ME / "night.jsonl"):
        i = r["id"]
        if i in done:
            continue
        img = read_image(str(ME / "night" / f"{i}.jpg"), ImageReadMode.RGB)
        x, gt = tf(img, torch.from_numpy(np.array(Image.open(ME / "mask" / f"{i}.png"))))
        pred = predict(model, x[None].cuda(), gt.shape, cfg["hw"]["precision"]).argmax(1)[0]
        c = confusion(pred, gt.cuda()).cpu().numpy().astype(np.float64)
        inter, present = np.diag(c), c.sum(1) > 0  # rows = ground truth: score only classes in the mask
        iou = inter[present] / (c.sum(0) + c.sum(1) - inter)[present]
        append(ME / "qc.jsonl", {"id": i, "brightness": round(brightness(img.permute(1, 2, 0).numpy()), 1),
                                 "miou": round(float(iou.mean()), 4)})
    rows = jsonl(ME / "qc.jsonl")
    print(f"{len(rows)} scored; mIoU median {np.median([r['miou'] for r in rows]):.3f}; "
          f"{sum(r['brightness'] >= a.max_brightness for r in rows)} too bright")


def overlay(img, mask):
    return (0.5 * img + 0.5 * PAL[mask]).astype(np.uint8)


def cmd_sheet(a):
    """Contact sheets, 8 rows each: day | day+mask (stage day), day | night | night+mask (night, export)."""
    if a.stage == "export":
        items = [(r["name"], ME / "day" / f"{r['id']}.jpg", ME / "images" / f"{r['name']}.jpg",
                  ME / "labels" / f"{r['name']}{SUFFIX}") for r in jsonl(ME / "provenance.jsonl")]
    else:
        rows = jsonl(ME / ("paste.jsonl" if a.stage == "day" else "night.jsonl"))[:a.n]
        items = [(r["id"], ME / "day" / f"{r['id']}.jpg", None if a.stage == "day" else ME / "night" / f"{r['id']}.jpg",
                  ME / "mask" / f"{r['id']}.png") for r in rows]
    d = ME / "sheets"
    d.mkdir(exist_ok=True)
    tw, th = 480, 270
    for k in range(0, len(items), 8):
        chunk = items[k:k + 8]
        ncol = 2 if a.stage == "day" else 3
        sheet = Image.new("RGB", (tw * ncol, th * len(chunk)))
        for r, (label, day_p, night_p, mask_p) in enumerate(chunk):
            mask = np.array(Image.open(mask_p))
            last = np.array(Image.open(night_p or day_p))
            tiles = [np.array(Image.open(day_p))] + ([last] if night_p else []) + [overlay(last, mask)]
            for c, t in enumerate(tiles):
                sheet.paste(Image.fromarray(t).resize((tw, th), Image.BILINEAR), (c * tw, r * th))
            ImageDraw.Draw(sheet).text((4, r * th + 4), label, fill=(255, 255, 0))
        sheet.save(d / f"{a.stage}_{k // 8:03d}.jpg", quality=90)
    print(f"{(len(items) + 7) // 8} sheets in {d}")


def cmd_export(a):
    pastes = {r["id"]: r for r in jsonl(ME / "paste.jsonl")}
    nights = {r["id"]: r for r in jsonl(ME / "night.jsonl")}
    reject = set(read_ids(ME / "reject.txt")) if (ME / "reject.txt").exists() else set()
    ok = [q for q in jsonl(ME / "qc.jsonl") if q["brightness"] < a.max_brightness and q["id"] not in reject]
    keep = sorted(ok, key=lambda q: -q["miou"])[:a.keep]  # drop the lowest B2 agreement = most geometry drift
    if len(keep) < a.keep:
        print(f"WARNING only {len(keep)} images pass; rerun paste/night/qc with a larger --n")
    rank = {i: k for k, i in enumerate(read_ids(SHARED / "base.txt"))}
    keep.sort(key=lambda q: rank[q["id"]])
    for sub in ("images", "labels"):  # derived from night/ + mask/: rebuilt from scratch on every export
        shutil.rmtree(ME / sub, ignore_errors=True)
        (ME / sub).mkdir()
    rows = []
    for k, q in enumerate(keep):
        name, i = f"{'phu_night' if ME == SHARED else ME.name}_{k:04d}", q["id"]
        shutil.copyfile(ME / "night" / f"{i}.jpg", ME / "images" / f"{name}.jpg")
        shutil.copyfile(ME / "mask" / f"{i}.png", ME / "labels" / f"{name}{SUFFIX}")
        rows.append({"name": name, **pastes[i], **{k2: v for k2, v in nights[i].items() if k2 != "id"},
                     "brightness": q["brightness"], "qc_miou": q["miou"]})
    (ME / "provenance.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    # final checks (spec §4): sizes, label values, no minival/test source
    held = set(read_ids(ROOT / "splits/minival.txt")) | set(read_ids(ROOT / "splits/test.txt"))
    srcs = {r["id"] for r in rows} | {p["src"] for r in rows for p in r["pastes"]}
    assert not srcs & held and srcs <= set(read_ids(OUT / "sources_phu.txt"))
    assert not {r["id"] for r in rows} & other_sets()
    for r in rows:
        m = np.array(Image.open(ME / "labels" / f"{r['name']}{SUFFIX}"))
        assert Image.open(ME / "images" / f"{r['name']}.jpg").size == (W, H) and m.shape == (H, W)
        assert set(np.unique(m).tolist()) <= set(range(19)) | {255}
    two = sum(len(r["pastes"]) for r in rows)
    print(f"exported {len(rows)} to {ME}; {two} pasted clusters; mIoU kept >= {min(q['miou'] for q in keep):.3f}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["split", "select", "bank", "paste", "night", "qc", "sheet", "export"])
    p.add_argument("--n", type=int, default=550, help="first n base images (paste, night, sheet)")
    p.add_argument("--keep", type=int, default=500)
    p.add_argument("--stage", choices=["day", "night", "export"], default="night")
    p.add_argument("--strength", type=float, default=0.65)
    p.add_argument("--cond", type=float, default=0.7, help="controlnet_conditioning_scale")
    p.add_argument("--steps", type=int, default=25)
    p.add_argument("--guidance", type=float, default=6.0)
    p.add_argument("--canny", type=int, nargs=2, default=[100, 200])
    p.add_argument("--max-brightness", type=float, default=70)
    p.add_argument("--set", default="phu", choices=["phu", "phu_dark"], help="output set; phu_dark = black-sky night")
    a = p.parse_args()
    global ME
    ME = OUT / a.set
    globals()[f"cmd_{a.step}"](a)


if __name__ == "__main__":
    main()
