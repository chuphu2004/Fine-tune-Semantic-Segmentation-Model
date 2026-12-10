"""IDD Cityscapes-style polygon JSON -> BDD100K 19-class trainId mask, plus letterbox
harmonization to the BDD frame size (1280x720).

Design (see configs/mappings/idd_to_bdd100k19.yaml):
- Polygons are painted in file order onto a *native* IDD id map (later objects overwrite),
  background = 'unlabeled'. One 256-entry lookup table converts native ids to BDD trainIds.
  Keeping the native map lets QC measure how many pixels come from ambiguous labels.
- strict_official=True disables project policy (skip_labels, draw field) so the drawing
  engine can be cross-checked pixel-for-pixel against the official json2labelImg.
- No source files are modified; callers decide where outputs go.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw

BDD19 = ('road', 'sidewalk', 'building', 'wall', 'fence', 'pole', 'traffic light', 'traffic sign',
         'vegetation', 'terrain', 'sky', 'person', 'rider', 'car', 'truck', 'bus', 'train',
         'motorcycle', 'bicycle')
IGNORE = 255
STATUSES = frozenset({'direct', 'ignored', 'ambiguous'})


class MappingError(ValueError):
    """Mapping file is malformed or inconsistent."""


class RasterError(ValueError):
    """A polygon annotation could not be rasterized."""


# ----------------------------------------------------------------------------- mapping

def validate_mapping(raw):
    """Return a list of human-readable errors (empty list == valid)."""
    errs = []
    if list(raw.get('target_classes') or []) != list(BDD19):
        errs.append('target_classes must equal the BDD100K 19-class list in trainId order')
    if raw.get('ignore_value') != IGNORE:
        errs.append(f'ignore_value must be {IGNORE}')
    labels = raw.get('labels') or {}
    if not labels:
        errs.append('labels is empty')
    seen = {}
    for name, spec in labels.items():
        spec = spec or {}
        nid, bdd, st = spec.get('id'), spec.get('bdd_train_id'), spec.get('status')
        if not isinstance(nid, int) or isinstance(nid, bool) or not 0 <= nid <= 254:
            errs.append(f'{name}: id must be int in [0,254]')
        elif nid in seen:
            errs.append(f'{name}: duplicate id {nid} (also {seen[nid]})')
        else:
            seen[nid] = name
        if st not in STATUSES:
            errs.append(f'{name}: invalid status {st!r}')
        if not isinstance(bdd, int) or isinstance(bdd, bool) or not (0 <= bdd < len(BDD19) or bdd == IGNORE):
            errs.append(f'{name}: bdd_train_id must be 0..18 or 255')
            continue
        if st == 'direct' and bdd == IGNORE:
            errs.append(f'{name}: direct label cannot map to ignore')
        if st == 'ignored' and bdd != IGNORE:
            errs.append(f'{name}: ignored label must map to 255')
        if bdd != spec.get('official_cs_train_id') and not spec.get('override_reason'):
            errs.append(f'{name}: bdd_train_id differs from official_cs_train_id without override_reason')
    if 'unlabeled' not in labels:
        errs.append("labels must define 'unlabeled' (canvas background)")
    elif (labels['unlabeled'] or {}).get('bdd_train_id') != IGNORE:
        errs.append("'unlabeled' must map to 255")
    for s in raw.get('skip_labels') or {}:
        if s not in labels:
            errs.append(f'skip_labels: unknown label {s!r}')
    z = raw.get('resize') or {}
    if z.get('policy') != 'letterbox_fit_inside':
        errs.append('resize.policy must be letterbox_fit_inside')
    if z.get('mask_resample') != 'NEAREST':
        errs.append('resize.mask_resample must be NEAREST (label masks must never be interpolated)')
    if z.get('image_resample') not in ('BILINEAR', 'BICUBIC', 'LANCZOS'):
        errs.append('resize.image_resample must be BILINEAR, BICUBIC or LANCZOS')
    if list(z.get('target') or []) != [1280, 720]:
        errs.append('resize.target must be [1280, 720]')
    return errs


def coverage(raw):
    """For each BDD class, which source labels feed it (split by direct / ambiguous)."""
    cov = {c: {'direct': [], 'ambiguous': []} for c in BDD19}
    for name, spec in (raw.get('labels') or {}).items():
        b = spec.get('bdd_train_id')
        if isinstance(b, int) and 0 <= b < len(BDD19) and spec.get('status') in ('direct', 'ambiguous'):
            cov[BDD19[b]][spec['status']].append(name)
    return cov


@dataclass(frozen=True, eq=False)
class Mapping:
    raw: dict
    name_to_id: dict
    id_to_name: dict
    status: dict
    lut: np.ndarray            # uint8[256]: native id -> BDD trainId
    background_id: int
    skip_labels: frozenset
    honor_draw: bool
    min_points: int
    target_size: tuple
    image_resample: int
    pad_image: tuple
    pad_mask: int


def load_mapping(path) -> Mapping:
    raw = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict):
        raise MappingError(f'{path}: top level must be a mapping')
    errs = validate_mapping(raw)
    if errs:
        raise MappingError(f'{path}: ' + '; '.join(errs))
    labels = raw['labels']
    lut = np.full(256, IGNORE, np.uint8)
    for spec in labels.values():
        lut[spec['id']] = spec['bdd_train_id']
    r, z = raw.get('rasterization') or {}, raw['resize']
    return Mapping(
        raw=raw,
        name_to_id={n: s['id'] for n, s in labels.items()},
        id_to_name={s['id']: n for n, s in labels.items()},
        status={n: s['status'] for n, s in labels.items()},
        lut=lut,
        background_id=labels['unlabeled']['id'],
        skip_labels=frozenset(raw.get('skip_labels') or {}),
        honor_draw=bool(r.get('honor_draw_field', True)),
        min_points=int(r.get('min_points', 3)),
        target_size=tuple(z['target']),
        image_resample=getattr(Image.Resampling, z['image_resample']),
        pad_image=tuple(z.get('pad_image_value', (0, 0, 0))),
        pad_mask=int(z.get('pad_mask_value', IGNORE)),
    )


# ----------------------------------------------------------------------------- raster

def _resolve(label, name_to_id):
    """Exact name, else Cityscapes-style '<name>group' fallback. Returns (name|None, stripped)."""
    if label in name_to_id:
        return label, False
    if isinstance(label, str) and label.endswith('group') and label[:-5] in name_to_id:
        return label[:-5], True
    return None, False


def _points(poly, idx, label):
    """Validate points but keep the raw numbers (int/float) exactly as official Annotation does;
    converting ints to float could change PIL's fill rasterization at edges."""
    out = []
    for p in poly:
        if (not isinstance(p, (list, tuple)) or len(p) != 2
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in p)):
            raise RasterError(f'object {idx} label {label!r}: malformed point {p!r}')
        out.append((p[0], p[1]))
    return out


def _canvas_size(ann):
    try:
        return int(ann['imgWidth']), int(ann['imgHeight'])
    except (KeyError, TypeError, ValueError) as e:
        raise RasterError(f'missing/invalid imgWidth/imgHeight: {e}') from e


def iter_drawable(ann: dict, mapping: Mapping, strict_official: bool = False, st=None, unknown=None):
    """Single source of truth for which objects get painted, in paint order.

    Yields (object_index, resolved_name, points). Updates the optional Counters `st` / `unknown`.
    Used by rasterize_native and rasterize_objects so the two can never apply different filters.
    """
    st = Counter() if st is None else st
    unknown = Counter() if unknown is None else unknown
    for i, obj in enumerate(ann.get('objects') or []):
        st['objects_total'] += 1
        if obj.get('deleted'):                       # official rule: plain truthiness
            st['skipped_deleted'] += 1
            continue
        name, stripped = _resolve(obj.get('label'), mapping.name_to_id)
        if name is None:
            unknown[str(obj.get('label'))] += 1
            continue
        st['group_suffix_stripped'] += int(stripped)
        if not strict_official:
            if name in mapping.skip_labels:
                st['skipped_policy_label'] += 1
                continue
            if mapping.honor_draw and 'draw' in obj and not obj['draw']:
                st['skipped_draw_false'] += 1
                continue
        pts = _points(obj.get('polygon') or [], i, name)
        if len(pts) < mapping.min_points:
            st['skipped_min_points'] += 1
            continue
        yield i, name, pts


def _fill(draw, pts, value, i, name):
    try:
        draw.polygon(pts, fill=value)
    except Exception as e:  # noqa: BLE001
        raise RasterError(f'object {i} label {name!r}: polygon fill failed ({e})') from e


def rasterize_objects(ann: dict, mapping: Mapping, strict_official: bool = False):
    """Object-index map (int32 HxW): 0 = no drawn object, k+1 = object k is the visible top layer.

    Same filters and paint order as rasterize_native, so per-object visible pixels can be measured
    (polygon-level survival after resize). Returns (array, {object_index: resolved_name}).
    """
    w, h = _canvas_size(ann)
    canvas = Image.new('I', (w, h), 0)
    draw = ImageDraw.Draw(canvas)
    names = {}
    for i, name, pts in iter_drawable(ann, mapping, strict_official):
        _fill(draw, pts, i + 1, i, name)
        names[i] = name
    return np.asarray(canvas, dtype=np.int32).copy(), names


def rasterize_native(ann: dict, mapping: Mapping, strict_official: bool = False):
    """Paint polygons onto a native-id canvas. Returns (uint8 HxW array, stats dict)."""
    w, h = _canvas_size(ann)
    canvas = Image.new('L', (w, h), mapping.background_id)
    draw = ImageDraw.Draw(canvas)
    st, unknown = Counter(), Counter()
    for i, name, pts in iter_drawable(ann, mapping, strict_official, st, unknown):
        _fill(draw, pts, mapping.name_to_id[name], i, name)
        st['drawn'] += 1
    native = np.asarray(canvas, dtype=np.uint8).copy()
    counts = np.bincount(native.ravel(), minlength=256)
    px = {mapping.id_to_name.get(k, f'id{k}'): int(c) for k, c in enumerate(counts) if c}
    amb = sum(c for n, c in px.items() if mapping.status.get(n) == 'ambiguous')
    stats = {**dict(st), 'unknown_labels': dict(unknown), 'native_pixel_counts': px,
             'ambiguous_pixel_fraction': amb / native.size, 'size': [w, h]}
    return native, stats


def to_bdd(native: np.ndarray, mapping: Mapping) -> np.ndarray:
    return mapping.lut[native]


# ----------------------------------------------------------------------------- resize

def letterbox_params(w, h, target=(1280, 720)):
    tw, th = target
    s = min(tw / w, th / h)
    nw, nh = min(tw, round(w * s)), min(th, round(h * s))
    px, py = (tw - nw) // 2, (th - nh) // 2
    return {'src_size': [w, h], 'scale': s, 'new_size': [nw, nh],
            'pad_ltrb': [px, py, tw - nw - px, th - nh - py]}


def harmonize(image: Image.Image, mask: np.ndarray, mapping: Mapping):
    """Letterbox image (smooth resample) and BDD mask (NEAREST) into target_size."""
    if image.size != (mask.shape[1], mask.shape[0]):
        raise RasterError(f'image size {image.size} != mask size {mask.shape[::-1]}')
    p = letterbox_params(*image.size, mapping.target_size)
    (nw, nh), (px, py) = p['new_size'], p['pad_ltrb'][:2]
    if image.mode != 'RGB':
        p['converted_from_mode'] = image.mode
        image = image.convert('RGB')
    m = Image.fromarray(np.ascontiguousarray(mask, dtype=np.uint8))
    if (nw, nh) != image.size:
        image = image.resize((nw, nh), mapping.image_resample)
        m = m.resize((nw, nh), Image.Resampling.NEAREST)
    out_img = Image.new('RGB', mapping.target_size, mapping.pad_image)
    out_img.paste(image, (px, py))
    out_m = Image.new('L', mapping.target_size, mapping.pad_mask)
    out_m.paste(m, (px, py))
    out = np.asarray(out_m, dtype=np.uint8).copy()
    before = {int(v) for v in np.unique(mask)} - {IGNORE}
    after = {int(v) for v in np.unique(out)} - {IGNORE}
    p['vanished_train_ids'] = sorted(before - after)
    p['new_train_ids'] = sorted(after - before)       # must always be empty
    return out_img, out, p


def convert_sample(json_path, image_path, mapping: Mapping, strict_official=False):
    """Read one pair, rasterize, map to BDD and harmonize. Returns (img, mask, meta)."""
    ann = json.loads(Path(json_path).read_text())
    native, stats = rasterize_native(ann, mapping, strict_official=strict_official)
    with Image.open(image_path) as im:
        im.load()
        image = im.copy()
    if list(image.size) != stats['size']:
        raise RasterError(f'image size {image.size} != annotation size {stats["size"]}')
    out_img, out_mask, lb = harmonize(image, to_bdd(native, mapping), mapping)
    return out_img, out_mask, {'raster': stats, 'letterbox': lb,
                               'mapping': f"{mapping.raw['mapping_id']}@v{mapping.raw['version']}"}
