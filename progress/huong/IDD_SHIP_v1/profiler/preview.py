"""Visual previews to verify how the scanner interprets target pixel values."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .scan import read_csv

MANIFEST_FIELDS = ['target', 'item_id', 'image_path', 'mask_path', 'profiled_pixels',
                   'recounted_pixels', 'match', 'preview']


def pick(rows, target, k):
    """Deterministic picks spread over the pixel-count range (p10/p50/p90 when k=3)."""
    sel = sorted((r for r in rows if int(r[f'{target}_present'])),
                 key=lambda r: (int(r[f'{target}_pixels']), r['item_id']))
    if not sel:
        return []
    qs = (0.1, 0.5, 0.9) if k == 3 else [i / max(k - 1, 1) for i in range(k)]
    idx = []
    for q in qs:
        i = min(int(round(q * (len(sel) - 1))), len(sel) - 1)
        if i not in idx:
            idx.append(i)
    return [sel[i] for i in idx]


def _panel(cfg, r, target, value, max_w):
    with Image.open(cfg.root / r['image_path']) as im:
        img = np.asarray(im.convert('RGB')).astype(np.float32)
    with Image.open(cfg.root / r['mask_path']) as m:
        mask = np.asarray(m) == value
    recount = int(mask.sum())
    over = img.copy()
    over[mask] = 0.45 * over[mask] + 0.55 * np.array([255, 0, 0], dtype=np.float32)
    left = Image.fromarray(over.astype(np.uint8))
    right = Image.fromarray((mask * 255).astype(np.uint8)).convert('RGB')
    w, h = left.size
    scale = min(1.0, max_w / w)
    size = (max(1, int(w * scale)), max(1, int(h * scale)))
    left = left.resize(size, Image.BILINEAR)
    right = right.resize(size, Image.NEAREST)
    ys, xs = np.nonzero(mask)
    if xs.size:  # yellow box keeps tiny objects visible after downscaling
        box = [int(xs.min() * scale) - 2, int(ys.min() * scale) - 2,
               int(xs.max() * scale) + 2, int(ys.max() * scale) + 2]
        ImageDraw.Draw(left).rectangle(box, outline=(255, 255, 0), width=2)
    bar = 22
    panel = Image.new('RGB', (size[0] * 2, size[1] + bar), (0, 0, 0))
    panel.paste(left, (0, bar))
    panel.paste(right, (size[0], bar))
    label = f"{target}={value} | {r['item_id']} | px={r[f'{target}_pixels']}"
    ImageDraw.Draw(panel).text((4, 4), label, fill=(255, 255, 0))
    return panel, recount


def make_previews(cfg, profile_dir, out_dir=None, per_class=3, max_width=640, log=print):
    profile_dir = Path(profile_dir)
    prof = profile_dir / 'dataset_profile.csv'
    if not prof.is_file():
        raise FileNotFoundError(f'{prof} not found; run the profile command first')
    rows = read_csv(prof)
    out = Path(out_dir) if out_dir else profile_dir / 'previews'
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for t, v in cfg.targets.items():
        panels = []
        for r in pick(rows, t, per_class):
            panel, recount = _panel(cfg, r, t, v, max_width)
            name = f"{t}__{r['split']}__{r['stem']}.png"
            panel.save(out / name)
            panels.append(panel)
            prof_px = int(r[f'{t}_pixels'])
            manifest.append({'target': t, 'item_id': r['item_id'], 'image_path': r['image_path'],
                             'mask_path': r['mask_path'], 'profiled_pixels': prof_px,
                             'recounted_pixels': recount, 'match': int(recount == prof_px), 'preview': name})
        if panels:
            sheet = Image.new('RGB', (max(p.width for p in panels), sum(p.height for p in panels)))
            y = 0
            for p in panels:
                sheet.paste(p, (0, y))
                y += p.height
            sheet.save(out / f'{t}__sheet.png')
        log(f'[preview] {t}: {len(panels)} examples')
    with open(out / 'preview_manifest.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        w.writerows(manifest)
    return manifest
