"""Polygon-outline previews for polygon_annotation profiles.

Only the selected annotation + image members are read from the archive (single streaming
pass, stopped as soon as all are found). Outlines are drawn from the same eligibility rules
used by the profiler; nothing is rasterized into masks.
"""
from __future__ import annotations

import csv
import json
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw

from .archive import iter_members
from .polygon_scan import BASIS, MODE, analyze, check_polygon, parse_flag

VERIFIED_COLOR = (255, 0, 0)      # verified=1
OTHER_COLOR = (255, 215, 0)       # verified=0 or unknown


def _pick(rows, t, per_class):
    pres = sorted((r for r in rows if int(r[f'{t}_polygons']) > 0),
                  key=lambda r: (int(r[f'{t}_polygons']), r['item_id']))
    if not pres:
        return []
    qs = [10, 50, 90] if per_class == 3 else (
        [50] if per_class == 1 else [round(100 * i / (per_class - 1)) for i in range(per_class)])
    picks, seen = [], set()
    for q in qs:
        r = pres[min(len(pres) - 1, round((len(pres) - 1) * q / 100))]
        if r['item_id'] not in seen:
            seen.add(r['item_id'])
            picks.append((q, r))
    return picks


def _eligible(cfg, doc, label):
    """Yield (points, verified) for eligible, structurally valid polygons of one label."""
    for o in doc.get(cfg.object_path) or []:
        if not isinstance(o, dict) or o.get(cfg.class_field) != label:
            continue
        if cfg.deleted_field and cfg.exclude_if_deleted and parse_flag(o.get(cfg.deleted_field)) is True:
            continue
        if (cfg.draw_field and cfg.exclude_if_not_drawable and cfg.draw_field in o
                and parse_flag(o[cfg.draw_field]) is False):
            continue
        code, _, _ = check_polygon(o.get(cfg.polygon_field), None, None)
        if code:
            continue
        v = parse_flag(o.get(cfg.verified_field)) if cfg.verified_field else None
        yield [(float(x), float(y)) for x, y in o[cfg.polygon_field]], v


def make_polygon_previews(cfg, profile_dir, out=None, per_class=3, max_width=640):
    profile_dir = Path(profile_dir)
    src = profile_dir / 'dataset_profile.csv'
    if not src.exists():
        raise FileNotFoundError(f'profile not found: {src}; run profile first')
    with open(src, newline='') as f:
        rows = list(csv.DictReader(f))
    out = Path(out) if out else profile_dir / 'previews'
    picks = {t: _pick(rows, t, per_class) for t in cfg.targets}
    needed = set()
    for lst in picks.values():
        for _, r in lst:
            needed.update([r['annotation_member'], r['image_member']])
    got = {}
    if needed:
        for name, _s, data, _safe in iter_members(cfg.archive, lambda n: n in needed and n not in got):
            if data is not None:
                got[name] = data
                if len(got) == len(needed):
                    break
    manifest = []
    for t, lst in picks.items():
        panels = []
        for q, r in lst:
            entry = {'target': t, 'percentile': q, 'item_id': r['item_id'], 'annotation_member': r['annotation_member'],
                     'image_member': r['image_member'], 'profiled_polygons': int(r[f'{t}_polygons']),
                     'profiling_mode': MODE, 'presence_basis': BASIS}
            ann, img_b = got.get(r['annotation_member']), got.get(r['image_member'])
            if ann is None or img_b is None:
                entry.update(match=False, reason='member not found in archive')
                manifest.append(entry)
                continue
            doc = json.loads(ann)
            recount = analyze(cfg, ann)['counts'][t]['polygons']
            img = Image.open(BytesIO(img_b)).convert('RGB')
            size_ok = img.size == (doc.get('imgWidth'), doc.get('imgHeight'))
            over = img.copy()
            d = ImageDraw.Draw(over)
            lw = max(1, round(img.width / 400))
            drawn = 0
            for pts, v in _eligible(cfg, doc, cfg.targets[t]):
                d.line(pts + pts[:1], fill=VERIFIED_COLOR if v is True else OTHER_COLOR, width=lw)
                drawn += 1
            s = min(1.0, max_width / img.width)
            size = (max(1, round(img.width * s)), max(1, round(img.height * s)))
            panel = Image.new('RGB', (size[0] * 2, size[1]))
            panel.paste(img.resize(size), (0, 0))
            panel.paste(over.resize(size), (size[0], 0))
            p = out / t / f"{r['stem'].replace('/', '__')}_p{q}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            panel.save(p)
            panels.append(panel)
            entry.update(panel=str(p), drawn_polygons=drawn, recount_polygons=recount, image_size_matches_json=size_ok,
                         match=(drawn == recount == entry['profiled_polygons']) and size_ok)
            manifest.append(entry)
        if panels:
            W, H = max(x.width for x in panels), sum(x.height for x in panels)
            sheet = Image.new('RGB', (W, H))
            y = 0
            for x in panels:
                sheet.paste(x, (0, y))
                y += x.height
            sheet.save(out / f'{t}__sheet.png')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'preview_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest
