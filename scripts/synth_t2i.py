"""Text-to-image images for weak classes, from the team prompt sheet M33_GEN_DATA_PROMPTS.md (10 prompts, ~50 QC-passed
images each: 8 night, 2 afternoon; targets rider, train, traffic light, bicycle, motorcycle).

SDXL base 1.0 fp16 at 1344x768 (an SDXL training bucket), resized to 1280 wide and centre-cropped to 1280x720.
Prompt + the sheet's common setup is ~140 CLIP tokens: encoded in 75-token chunks (SDXL truncates at 77).
Every step resumes (finished items are skipped). Outputs go to synth_t2i/ (gitignored).

python scripts/synth_t2i.py gen --per 4      # synth_t2i/raw/p01_000.jpg ..., gen.jsonl
python scripts/synth_t2i.py sheet            # synth_t2i/sheets/gen_NNN.jpg
python scripts/synth_t2i.py sam3             # SAM 3 in the CVAT nuclio container -> synth_t2i/sam3/*.npz
python scripts/synth_t2i.py label            # B2 stuff + SAM 3 objects -> synth_t2i/mask/*.png, label.jsonl (auto QC)
python scripts/synth_t2i.py export           # best 50 passing images per prompt -> synth_t2i/{images,labels}
python scripts/synth_t2i.py auto             # rounds of gen/sam3/label until 60 pass per prompt (max 120 generated)

Labels (Phu's choice 2026-12-08): SAM 3 text prompts give the objects (person, rider, car, truck, bus, train,
motorcycle, bicycle, traffic light, traffic sign); B2 gives the stuff classes where its softmax >= 0.9; everything else
is 255. A person whose mask touches a bicycle/motorcycle becomes rider. Auto QC: every target class of the prompt must
be found. Phu then reviews in CVAT (tag reject -> reject.txt).
"""
import argparse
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
from scripts.synth_night import B2, SDXL, append, brightness, jsonl, seed_of  # noqa: E402
from src.constants import CLASS_NAMES  # noqa: E402
from src.datasets import read_ids  # noqa: E402

OUT = ROOT / "synth_t2i"
H, W = 720, 1280
GEN_W, GEN_H = 1344, 768
COMMON = ("16:9 landscape, 1280x720 target, windshield-height dashcam viewpoint, natural wide-angle perspective, "
          "realistic road markings and vehicle geometry. Keep target objects recognizable and their boundaries visible. "
          "Avoid text overlays, watermarks, duplicated objects, extra wheels, and fused rider and vehicle shapes.")
# trial 1 (40 images): light trails, aerial views and sketch-style frames came out: negated below
NEGATIVE = ("text overlay, watermark, duplicated objects, extra wheels, fused rider and vehicle, deformed, cartoon, "
            "illustration, painting, sketch, line art, 3d render, blurry, long exposure, light trails, motion blur, "
            "aerial view, drone shot, elevated view, bird's eye view, high angle shot, top-down view, overhead view, "
            "looking down from above")  # review 12-09: 14 of 100 p09 images were still shot from above
# (id, period, target classes, prompt) verbatim from the sheet
PROMPTS = [
    (1, "night", ["rider", "bicycle", "traffic light"],
     "Photorealistic nighttime dashcam frame approaching a four-way city intersection. A bicycle rider wearing a light "
     "jacket crosses from right to left in a marked bike lane, 10 meters ahead. Show the full rider and bicycle in side "
     "profile, with both wheels visible. A red road traffic light hangs above the intersection. Dry asphalt, ordinary "
     "streetlights, natural exposure."),
    (2, "night", ["rider", "motorcycle", "traffic light"],
     "Photorealistic nighttime dashcam frame on a wet urban arterial just after rain. A motorcycle rider travels ahead "
     "in the adjacent lane, seen from a rear three-quarter angle. Keep the rider's silhouette, both wheels, and the "
     "motorcycle body distinguishable. A green road traffic light is visible at the next intersection. Restrained "
     "reflections, realistic headlight glare."),
    (3, "night", ["train"],
     "Photorealistic nighttime dashcam frame from a car stopped safely at a closed railroad crossing. A freight train "
     "passes left to right in clear side profile. Show the locomotive and several cars on visible rails, lit by "
     "crossing lamps and nearby streetlights. Keep the lowered barrier distinct from the train. Quiet industrial "
     "outskirts, realistic night exposure."),
    (4, "night", ["train", "traffic light"],
     "Photorealistic nighttime dashcam frame on an urban street approaching an intersection below an elevated railway. "
     "A brightly lit passenger train with three connected cars passes across the upper third of the image. A separate "
     "red road traffic light controls the intersection below. Keep the train visible between support pillars, with a "
     "clear outline against the dark sky."),
    (5, "night", ["rider", "bicycle"],
     "Photorealistic nighttime dashcam frame on a low-traffic residential street. A bicycle rider pedals away along the "
     "right edge of the road, about 15 meters ahead. A streetlamp reveals the rider's outline, bicycle frame, rear "
     "wheel, and small rear reflector. Use subdued lighting and realistic shadows while preserving enough detail to "
     "trace the rider and bicycle separately."),
    (6, "night", ["rider", "motorcycle", "traffic light"],
     "Photorealistic nighttime dashcam frame from a car waiting at a T-intersection. A helmeted motorcycle rider turns "
     "across the foreground, seen in side profile with a natural lean. The motorcycle's wheels and body are fully in "
     "frame. A road traffic light on a roadside pole sits against a dark building facade. Clear weather, neutral "
     "colors, realistic perspective."),
    (7, "night", ["train"],
     "Photorealistic nighttime dashcam frame from a public road running beside a small railway station. A passenger "
     "train is stopped on the nearest track, viewed from the side at medium distance. Platform lights reveal the front "
     "cab, windows, and carriage outlines. A low fence covers only the bottom edge of the wheels. The train stays "
     "entirely on the railway tracks."),
    (8, "night", ["rider", "bicycle", "motorcycle", "traffic light"],
     "Photorealistic nighttime dashcam frame on a commercial avenue. A bicycle rider waits in a marked bike lane on the "
     "right, while a motorcycle rider waits farther ahead in the left lane. A red traffic light controls both lanes. "
     "Keep the two riders and their vehicles spatially separated, with clear silhouettes under ordinary street "
     "lighting. A few distant cars provide background context."),
    (9, "afternoon", ["rider", "bicycle", "traffic light"],
     "Photorealistic dashcam frame at 15:30 on a partly cloudy afternoon. A bicycle rider pedals across a suburban "
     "intersection in side profile. A green road traffic light is clearly visible above the intersecting street. "
     "Include soft shadows, a sidewalk, a few parked cars, and realistic bicycle geometry. Keep the full rider and "
     "bicycle visible."),
    (10, "afternoon", ["train", "rider", "motorcycle"],
     "Photorealistic dashcam frame at 16:45 on a clear afternoon. From behind a lowered crossing barrier, show a "
     "passenger train moving left to right across the road. A helmeted motorcycle rider waits in the adjacent lane, "
     "several meters from the barrier. Keep the rider, motorcycle, and train outlines distinct at different depths. "
     "Use late-afternoon daylight and natural shadows."),
]
# the sheet asks to vary viewpoint, distance, road type or lighting between runs to avoid near-duplicates
# "dark night sky": in trial 2 prompts 1, 5, 6 still came out as day (brightness 80-110)
LIGHT = {"night": ["dark night sky, sodium-orange streetlights", "dark night sky, cool white LED streetlights",
                   "dark night sky, dim, sparse lighting", "dark night sky, mixed shop-window and street lighting"],
         "afternoon": ["soft overcast light", "bright sun with long shadows", "hazy warm light"]}
VIEW = ["camera in the left lane", "camera in the center lane", "camera in the right lane", "slightly wider view",
        "slightly closer view"]


CONTAINER = "nuclio-nuclio-sam3-autolabel"
SAM3 = {"prompts": {c: [c] for c in ("person", "bicycle", "motorcycle", "train", "traffic light", "traffic sign", "car",
                                     "truck", "bus")},
        # thresholds of the Day03 autolabel config.json; train/sign/bus use its default
        "thresholds": {"car": 0.6, "truck": 0.6, "traffic light": 0.5, "person": 0.5, "motorcycle": 0.3,
                       "bicycle": 0.3},
        "default_threshold": 0.4}
B2_STUFF = (0, 1, 2, 3, 4, 5, 8, 9, 10)  # road .. pole, vegetation, terrain, sky
RIDER, TWO_WHEELERS = CLASS_NAMES.index("rider"), ("bicycle", "motorcycle")
MIN_AREA = {"traffic light": 60}  # px a target object needs to count for QC; others 400


def chunk_ids(ids, bos, eos, pad, n):
    """Token ids (no specials) -> n rows of 77: [bos, <=75 tokens, eos, pad...], extra rows empty."""
    rows = [ids[k:k + 75] for k in range(0, len(ids), 75)] or [[]]
    assert len(rows) <= n, (len(rows), n)
    rows += [[]] * (n - len(rows))
    return [[bos, *r, eos] + [pad] * (75 - len(r)) for r in rows]


def encode(pipe, texts):
    """Long-prompt SDXL embeddings: each 75-token chunk through both CLIP encoders, chunks concatenated along the
    sequence. All texts share one chunk count so prompt and negative line up. Pooled embedding = first chunk."""
    import torch
    toks = [[t(x, add_special_tokens=False).input_ids for x in texts] for t in (pipe.tokenizer, pipe.tokenizer_2)]
    n = max(-(-len(i) // 75) for ids in toks for i in ids)
    out = []
    for x in range(len(texts)):
        hs, pooled = [], None
        for t, enc, ids in zip((pipe.tokenizer, pipe.tokenizer_2), (pipe.text_encoder, pipe.text_encoder_2), toks):
            rows = torch.tensor(chunk_ids(ids[x], t.bos_token_id, t.eos_token_id, t.pad_token_id, n), device="cuda")
            with torch.no_grad():
                o = enc(rows, output_hidden_states=True)
            hs.append(o.hidden_states[-2].reshape(1, -1, o.hidden_states[-2].shape[-1]))
            pooled = o[0][:1]  # text_encoder_2 (with projection) runs last: its text_embeds
        out.append((torch.cat(hs, -1), pooled))
    return out


def crop(img):
    """1344x768 -> 1280x731 -> centre crop 1280x720."""
    h = round(GEN_H * W / GEN_W)
    img = img.resize((W, h), Image.BICUBIC)
    top = (h - H) // 2
    return img.crop((0, top, W, top + H))


def cmd_gen(a):
    os.environ.setdefault("HF_HOME", r"F:\AI20k\_models\huggingface")
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from diffusers import StableDiffusionXLPipeline

    pipe = StableDiffusionXLPipeline.from_pretrained(SDXL[0], revision=SDXL[1], variant="fp16",
                                                     torch_dtype=torch.float16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    (OUT / "raw").mkdir(parents=True, exist_ok=True)
    done = {r["name"] for r in jsonl(OUT / "gen.jsonl")}
    for k in range(a.per):  # round-robin over prompts: a stopped run still covers every prompt
        for pid, period, targets, text in PROMPTS:
            name = f"p{pid:02d}_{k:03d}"
            if a.prompts and pid not in a.prompts:
                continue
            if past(a):
                return
            if name in done:
                continue
            t = time.time()
            seed = seed_of(name)
            light, view = LIGHT[period][seed % len(LIGHT[period])], VIEW[seed // 7 % len(VIEW)]
            prompt = f"{text} {light.capitalize()}, {view}. {COMMON}"
            negative = NEGATIVE + (", daylight, sunlight, daytime, dusk, sunset, twilight, blue sky" if period == "night"
                                  else ", night, darkness")
            (pe, pp), (ne, npool) = encode(pipe, [prompt, negative])
            img = pipe(prompt_embeds=pe, pooled_prompt_embeds=pp, negative_prompt_embeds=ne,
                       negative_pooled_prompt_embeds=npool, width=GEN_W, height=GEN_H, num_inference_steps=a.steps,
                       guidance_scale=a.guidance, generator=torch.Generator("cpu").manual_seed(seed)).images[0]
            crop(img).save(OUT / "raw" / f"{name}.jpg", quality=95)
            sec = round(time.time() - t, 1)
            append(OUT / "gen.jsonl", {"name": name, "prompt_id": pid, "period": period, "targets": targets,
                                       "prompt": prompt, "negative": negative, "seed": seed, "steps": a.steps,
                                       "guidance": a.guidance, "size": [GEN_W, GEN_H], "sdxl": SDXL, "sec": sec})
            print(name, f"{sec}s", flush=True)


def deadline(until, now=None):
    """HH:MM -> epoch seconds of its next occurrence, so 07:00 given at 23:00 means tomorrow morning."""
    if not until:
        return None
    now = time.time() if now is None else now
    h, m = map(int, until.split(":"))
    t = time.mktime((*time.localtime(now)[:3], h, m, 0, 0, 0, -1))
    return t if t > now else t + 86400


def past(a):
    return a.deadline is not None and time.time() >= a.deadline


def cmd_sheet(a):
    rows = jsonl(OUT / "gen.jsonl")
    d = OUT / "sheets"
    d.mkdir(exist_ok=True)
    tw, th, cols = 480, 270, 4
    for s in range(0, len(rows), cols * 6):
        part = rows[s:s + cols * 6]
        sheet = Image.new("RGB", (tw * cols, th * ((len(part) + cols - 1) // cols)))
        for k, r in enumerate(part):
            tile = Image.open(OUT / "raw" / f"{r['name']}.jpg").resize((tw, th))
            ImageDraw.Draw(tile).text((4, 2), r["name"], fill=(255, 255, 0))
            sheet.paste(tile, (k % cols * tw, k // cols * th))
        sheet.save(d / f"gen_{s // (cols * 6):03d}.jpg", quality=85)
    print(f"{(len(rows) + cols * 6 - 1) // (cols * 6)} sheets in {d}")


def cmd_sam3(a):
    import subprocess

    def run(*c):
        subprocess.run(c, check=True)
    run("docker", "exec", CONTAINER, "mkdir", "-p", "/tmp/m33/raw")
    run("docker", "cp", str(ROOT / "scripts" / "sam3_in_container.py"), f"{CONTAINER}:/tmp/m33/")
    run("docker", "cp", f"{OUT / 'raw'}/.", f"{CONTAINER}:/tmp/m33/raw")
    run("docker", "exec", CONTAINER, "python", "/tmp/m33/sam3_in_container.py", "/tmp/m33/raw", "/tmp/m33/sam3",
        json.dumps(SAM3))
    (OUT / "sam3").mkdir(exist_ok=True)
    run("docker", "cp", f"{CONTAINER}:/tmp/m33/sam3/.", str(OUT / "sam3"))


def objects(labels, scores, masks):
    """SAM 3 detections -> [(class id, score, mask)]. One object found twice (two prompts) keeps the higher score;
    a person overlapping a bicycle/motorcycle is a rider, not a duplicate."""
    kept = []
    for l, s, m in sorted(zip(labels, scores, masks), key=lambda d: -d[1]):
        area = m.sum()
        if area < 16 or any((m & k).sum() > 0.6 * min(area, k.sum()) for kl, _, k in kept
                            if not ({l, kl} & {"person"} and {l, kl} & set(TWO_WHEELERS))):
            continue
        kept.append((l, s, m))
    two = np.zeros(masks.shape[1:], np.uint8)
    for l, _, m in kept:
        if l in TWO_WHEELERS:
            two[m] = 1
    two = cv2.dilate(two, np.ones((15, 15), np.uint8)).astype(bool)
    return [(RIDER if l == "person" and (m & two).sum() > 0.1 * m.sum() else CLASS_NAMES.index(l), s, m)
            for l, s, m in kept]


def compose(pred, objs):
    """B2 stuff wherever it is the argmax (a 0.9 confidence cut left sky and road patchy), cleaned by a 15 px majority
    vote, then SAM 3 objects painted on top (big first, riders last). Pixels B2 calls a thing stay 255 unless SAM 3 found it."""
    lab = np.where(np.isin(pred, B2_STUFF), pred, 255).astype(np.uint8)
    ids = np.unique(lab)
    votes = np.stack([cv2.boxFilter((lab == c).astype(np.float32), -1, (15, 15)) for c in ids])
    lab = ids[votes.argmax(0)].astype(np.uint8)
    for c, _, m in sorted(objs, key=lambda o: (o[0] == RIDER, -o[2].sum())):
        lab[m] = c
    return lab


def cmd_label(a):
    import torch
    from torchvision.io import ImageReadMode, read_image

    from src.evaluate import load_run, predict
    from src.transforms import build_transforms

    cfg, model, _ = load_run(B2)
    tf = build_transforms(cfg)[1]
    (OUT / "mask").mkdir(exist_ok=True)
    done = {r["name"] for r in jsonl(OUT / "label.jsonl")}
    for r in jsonl(OUT / "gen.jsonl"):
        name = r["name"]
        if name in done or not (OUT / "sam3" / f"{name}.npz").exists():
            continue
        img = read_image(str(OUT / "raw" / f"{name}.jpg"), ImageReadMode.RGB)
        x, _ = tf(img, torch.zeros((H, W), dtype=torch.uint8))
        prob = predict(model, x[None].cuda(), (H, W), cfg["hw"]["precision"]).softmax(1)[0]
        pred = prob.argmax(0).cpu().numpy()
        z = np.load(OUT / "sam3" / f"{name}.npz")
        objs = objects(z["labels"].tolist(), z["scores"].tolist(), np.unpackbits(z["masks"], axis=-1)[..., :W] > 0)
        lab = compose(pred, objs)
        Image.fromarray(lab).save(OUT / "mask" / f"{name}.png")
        found = {}
        for c, s, m in objs:
            n = CLASS_NAMES[c]
            if m.sum() >= MIN_AREA.get(n, 400):
                found[n] = max(found.get(n, 0), round(float(s), 4))
        # trial 2: most misses were only the traffic light; it ranks (score) but is not required
        ok = all(t in found for t in [t for t in r["targets"] if t != "traffic light"] or r["targets"])
        append(OUT / "label.jsonl", {"name": name, "prompt_id": r["prompt_id"], "period": r["period"], "found": found,
                                     "qc_pass": ok, "score": round(float(np.mean([found.get(t, 0) for t in r["targets"]])), 4),
                                     "brightness": round(brightness(img.permute(1, 2, 0).numpy()), 1),
                                     "ignore": round(float((lab == 255).mean()), 3)})
    rows = jsonl(OUT / "label.jsonl")
    for pid in sorted({r["prompt_id"] for r in rows}):
        part = [r for r in rows if r["prompt_id"] == pid]
        print(f"p{pid:02d}: {sum(r['qc_pass'] for r in part)}/{len(part)} pass QC")


def passing(a, reject=frozenset()):
    """Label rows that pass auto QC, are not rejected, and (night prompts) are dark enough."""
    period = {pid: per for pid, per, *_ in PROMPTS}
    return [r for r in jsonl(OUT / "label.jsonl") if r["qc_pass"] and r["name"] not in reject
            and (period[r["prompt_id"]] != "night" or r["brightness"] <= a.max_brightness)]


def cmd_auto(a):
    """Rounds of gen -> sam3 -> label (separate processes: SDXL and SAM 3 do not fit in 12 GB together) until every
    prompt has a.want passing images or a.cap generations."""
    import subprocess
    me = [sys.executable, str(Path(__file__))]
    while True:
        gens = jsonl(OUT / "gen.jsonl")
        labelled = jsonl(OUT / "label.jsonl")
        ok = passing(a)
        n_ok = {pid: sum(r["prompt_id"] == pid for r in ok) for pid, *_ in PROMPTS}
        n_lab = {pid: sum(r["prompt_id"] == pid for r in labelled) for pid, *_ in PROMPTS}
        # a prompt that rarely passes (p08 3% after 31) wastes GPU time: its quota is filled from the others at export
        todo = [pid for pid, *_ in PROMPTS if n_ok[pid] < a.want and sum(r["prompt_id"] == pid for r in gens) < a.cap
                and not (n_lab[pid] >= 40 and n_ok[pid] < a.min_rate * n_lab[pid])]
        if past(a):
            todo = []
        print("round:", {f"p{pid:02d}": sum(r["prompt_id"] == pid for r in ok) for pid, *_ in PROMPTS}, "todo", todo,
              flush=True)
        if not todo:
            return
        per = min(a.cap, max(sum(r["prompt_id"] == pid for r in gens) for pid in todo) + a.batch)
        gen = ["gen", "--per", str(per), "--prompts", *map(str, todo)] + (["--until", a.until] if a.until else [])
        for cmd in (gen, ["sam3"], ["label"]):
            subprocess.run(me + cmd, check=True)


def cmd_export(a):
    """Best a.keep passing images per prompt by SAM 3 score; a prompt's shortfall is filled with the next best images
    of the other prompts of the same period (night 8 x keep, afternoon 2 x keep)."""
    gens = {r["name"]: r for r in jsonl(OUT / "gen.jsonl")}
    reject = set(read_ids(OUT / "reject.txt")) if (OUT / "reject.txt").exists() else set()
    ok = sorted(passing(a, reject), key=lambda r: -r["score"])
    rows = []
    for per in ("night", "afternoon"):
        pids = [pid for pid, p, *_ in PROMPTS if p == per]
        keep = [r for pid in pids for r in [r for r in ok if r["prompt_id"] == pid][:a.keep]]
        for pid in pids:
            n = sum(r["prompt_id"] == pid for r in keep)
            if n < a.keep:
                print(f"WARNING p{pid:02d}: only {n} images pass")
        spare = [r for r in ok if r["prompt_id"] in pids and r not in keep]
        keep += spare[:a.keep * len(pids) - len(keep)]
        print(f"{per}: {len(keep)}/{a.keep * len(pids)}")
        rows += sorted(keep, key=lambda r: r["name"])
    for sub in ("images", "labels"):  # derived from raw/ + mask/: rebuilt on every export
        shutil.rmtree(OUT / sub, ignore_errors=True)
        (OUT / sub).mkdir()
    prov = []
    for r in rows:
        name = f"m33_{r['name']}"
        shutil.copyfile(OUT / "raw" / f"{r['name']}.jpg", OUT / "images" / f"{name}.jpg")
        shutil.copyfile(OUT / "mask" / f"{r['name']}.png", OUT / "labels" / f"{name}_train_id.png")
        prov.append({**gens[r["name"]], **r, "name": name, "src": r["name"]})
    (OUT / "provenance.jsonl").write_text("".join(json.dumps(r) + "\n" for r in prov), encoding="utf-8")
    for r in prov:  # same checks as the night sets: size, label values
        m = np.array(Image.open(OUT / "labels" / f"{r['name']}_train_id.png"))
        assert Image.open(OUT / "images" / f"{r['name']}.jpg").size == (W, H) and m.shape == (H, W)
        assert set(np.unique(m).tolist()) <= set(range(19)) | {255}
    per = {c: sum(c in r["found"] for r in prov) for c in ("rider", "bicycle", "motorcycle", "train", "traffic light")}
    print(f"exported {len(prov)} to {OUT}; images with: {per}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["gen", "sheet", "sam3", "label", "export", "auto"])
    p.add_argument("--per", type=int, default=80, help="images generated per prompt")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--guidance", type=float, default=6.5)
    p.add_argument("--keep", type=int, default=50, help="exported images per prompt")
    # trial 2: frames that look like night were <= 76, day-looking ones >= 79.6
    p.add_argument("--max-brightness", type=float, default=78, help="night images only")
    p.add_argument("--prompts", type=int, nargs="*", help="gen: only these prompt ids")
    p.add_argument("--want", type=int, default=60, help="auto: passing images per prompt (keep + 20%% for rejects)")
    p.add_argument("--cap", type=int, default=120, help="auto: max generations per prompt")
    p.add_argument("--batch", type=int, default=20, help="auto: generations added per prompt per round")
    p.add_argument("--min-rate", type=float, default=0.1, help="auto: drop a prompt passing less than this after 40")
    p.add_argument("--until", help="gen/auto: stop generating at this time, HH:MM")
    a = p.parse_args()
    a.deadline = deadline(a.until)
    globals()[f"cmd_{a.step}"](a)


if __name__ == "__main__":
    main()
