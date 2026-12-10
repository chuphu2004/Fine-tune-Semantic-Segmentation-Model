"""Annotation-level profiling for polygon JSON sources (profiling_mode=polygon_annotation).

The archive is streamed read-only; nothing is extracted to disk. Polygons are NOT
rasterized, so no pixel counts or pixel ratios are produced (D-008). Per-item results
are appended to <out>/_work/rows.jsonl so an interrupted run can resume.
"""
from __future__ import annotations

import csv
import json
import math
import time
from collections import Counter
from pathlib import Path

from .archive import iter_members
from .scan import ResumeError

MODE = 'polygon_annotation'
BASIS = 'eligible_polygon'
PRESENCE_DEFINITION = ('class present = at least one object with the exact source label that is not deleted, '
                       'not draw=false, and has a structurally valid polygon. This does not guarantee visible '
                       'pixels after rasterization or overlap resolution.')
AREA_NOTE = ('geom_area_pre_overlap = sum of shoelace polygon areas in source pixel coordinates, before '
             'overlap resolution and rasterization. It is NOT visible pixel area.')
PIXEL_METRICS_NOTE = 'not computed: polygon rasterization / overlap policy is unresolved (D-008)'
ERROR_FIELDS = ['item_id', 'split', 'stem', 'code', 'severity', 'detail', 'object_index', 'label',
                'annotation_member', 'image_member']
COUNT_KEYS = ['polygons', 'verified', 'unverified', 'verified_unknown', 'deleted', 'not_drawable', 'invalid']


# ---------------------------------------------------------------- helpers
def classify(cfg, name):
    """Return (split, 'ann'|'img', stem) for a member of interest, else None."""
    for s in cfg.splits.values():
        for kind, prefix, suffix in (('ann', s.annotations, cfg.annotation_suffix),
                                     ('img', s.images, cfg.image_suffix)):
            if prefix and name.startswith(prefix + '/') and name.endswith(suffix):
                stem = name[len(prefix) + 1: -len(suffix)]
                if stem:
                    return s.name, kind, stem
    return None


def parse_flag(v):
    """True/False for bool or 0/1 (int or str); None if missing or unparseable."""
    if isinstance(v, bool):
        return v
    if isinstance(v, int) and v in (0, 1):
        return bool(v)
    if isinstance(v, str) and v.strip().lower() in ('0', '1', 'true', 'false'):
        return v.strip().lower() in ('1', 'true')
    return None


def check_polygon(poly, w, h):
    """Return (invalid_code | None, geometric_area | None, warning_code | None)."""
    if not isinstance(poly, list):
        return 'polygon_not_list', None, None
    pts = []
    for p in poly:
        if not (isinstance(p, (list, tuple)) and len(p) == 2):
            return 'polygon_bad_point', None, None
        if any(isinstance(c, bool) or not isinstance(c, (int, float)) for c in p):
            return 'polygon_non_numeric', None, None
        if not all(math.isfinite(c) for c in p):
            return 'polygon_non_finite', None, None
        pts.append((float(p[0]), float(p[1])))
    if len(pts) < 3:
        return 'polygon_too_few_points', None, None
    if len(set(pts)) < 3:
        return 'polygon_degenerate', None, None
    area = 0.0
    for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1]):
        area += x1 * y2 - x2 * y1
    area = abs(area) / 2.0
    if area <= 0.0:
        return 'polygon_zero_area', None, None
    warn = None
    if w and h and any(x < 0 or y < 0 or x > w or y > h for x, y in pts):
        warn = 'polygon_out_of_bounds'   # kept eligible; clipping is a rasterization decision
    return None, area, warn


def percentiles(vals, qs=(10, 50, 90)):
    """Linear-interpolated percentiles (numpy default method); {} if empty."""
    v = sorted(vals)
    if not v:
        return {}
    out = {}
    for q in qs:
        k = (len(v) - 1) * q / 100.0
        lo, hi = math.floor(k), math.ceil(k)
        out[f'p{q}'] = v[lo] + (v[hi] - v[lo]) * (k - lo)
    out['min'], out['max'], out['n'] = v[0], v[-1], len(v)
    return out


# ---------------------------------------------------------------- per-annotation analysis
def analyze(cfg, data):
    """Analyze one polygon JSON. Returns a JSON-serialisable record."""
    label_to_target = {lbl: t for t, lbl in cfg.targets.items()}
    counts = {t: {k: 0 for k in COUNT_KEYS} for t in cfg.targets}
    areas = {t: 0.0 for t in cfg.targets}
    errors, labels = [], Counter()
    rec = {'status': 'ok', 'img_width': None, 'img_height': None, 'n_objects': None,
           'counts': counts, 'areas': areas, 'errors': errors, 'labels': labels}
    try:
        doc = json.loads(data)
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        rec['status'] = 'fatal'
        errors.append({'code': 'annotation_unreadable', 'severity': 'fatal', 'detail': str(e)[:200]})
        return rec
    objs = doc.get(cfg.object_path) if isinstance(doc, dict) else None
    if not isinstance(objs, list):
        rec['status'] = 'fatal'
        errors.append({'code': 'objects_missing', 'severity': 'fatal',
                       'detail': f'{cfg.object_path!r} is not a list'})
        return rec
    w, h = doc.get('imgWidth'), doc.get('imgHeight')
    ok_size = all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in (w, h))
    if ok_size:
        rec['img_width'], rec['img_height'] = w, h
    else:
        w = h = None
        errors.append({'code': 'image_size_missing', 'severity': 'item_warning',
                       'detail': 'imgWidth/imgHeight missing or invalid; bounds check skipped'})
    rec['n_objects'] = len(objs)
    for i, o in enumerate(objs):
        if not isinstance(o, dict) or not isinstance(o.get(cfg.class_field), str):
            errors.append({'code': 'object_malformed', 'severity': 'object_warning', 'object_index': i,
                           'detail': 'object is not a mapping or has no string label'})
            continue
        lbl = o[cfg.class_field]
        deleted = cfg.deleted_field and cfg.exclude_if_deleted and parse_flag(o.get(cfg.deleted_field)) is True
        if not deleted:
            labels[lbl] += 1
        t = label_to_target.get(lbl)
        if t is None:
            continue
        c = counts[t]
        if deleted:
            c['deleted'] += 1
            continue
        if cfg.draw_field and cfg.exclude_if_not_drawable and cfg.draw_field in o:
            d = parse_flag(o[cfg.draw_field])
            if d is False:
                c['not_drawable'] += 1
                continue
            if d is None:
                errors.append({'code': 'draw_flag_unparseable', 'severity': 'object_warning', 'object_index': i,
                               'label': lbl, 'detail': repr(o[cfg.draw_field])[:80]})
        code, area, warn = check_polygon(o.get(cfg.polygon_field), w, h)
        if code:
            c['invalid'] += 1
            errors.append({'code': code, 'severity': 'object_invalid', 'object_index': i, 'label': lbl})
            continue
        if warn:
            errors.append({'code': warn, 'severity': 'object_warning', 'object_index': i, 'label': lbl})
        c['polygons'] += 1
        areas[t] += area
        v = parse_flag(o.get(cfg.verified_field)) if cfg.verified_field else None
        c['verified' if v is True else 'unverified' if v is False else 'verified_unknown'] += 1
    return rec


# ---------------------------------------------------------------- work-file / resume
def _load_work(work):
    """Load rows.jsonl (last record per item wins); drop a partial trailing line."""
    f = work / 'rows.jsonl'
    if not f.exists():
        return {}
    text = f.read_text()
    if text and not text.endswith('\n'):
        text = text[: text.rfind('\n') + 1]
        f.write_text(text)
    done = {}
    for line in text.splitlines():
        try:
            r = json.loads(line)
            done[r['item_id']] = r
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
    return done


def _check_state(cfg, work):
    st = work / 'state.json'
    stat = cfg.archive.stat()
    cur = {'mode': MODE, 'source_id': cfg.source_id, 'config_hash': cfg.config_hash,
           'archive': str(cfg.archive), 'archive_size': stat.st_size, 'archive_mtime': int(stat.st_mtime)}
    if st.exists():
        old = json.loads(st.read_text())
        diff = [k for k in cur if old.get(k) != cur[k]]
        if diff:
            raise ResumeError(f'{work} was created with different {diff}; use a new --out or delete {work}')
    else:
        work.mkdir(parents=True, exist_ok=True)
        st.write_text(json.dumps(cur, indent=2) + '\n')


# ---------------------------------------------------------------- main entry
def run_polygon_profile(cfg, splits, out, limit=None, dry_run=False, progress_every=500):
    out = Path(out)
    work = out / '_work'
    want_splits = set(splits)
    done = {}
    if not dry_run:
        _check_state(cfg, work)
        done = _load_work(work)
    inv = {s: {'ann': {}, 'img': {}} for s in cfg.splits}
    unsafe, taken = [], [0]

    def want(name):
        if dry_run:
            return False
        c = classify(cfg, name)
        if not c or c[1] != 'ann' or c[0] not in want_splits or f'{c[0]}/{c[2]}' in done:
            return False
        if limit is not None and taken[0] >= limit:
            return False
        taken[0] += 1
        return True

    t0, n_new, n_members = time.time(), 0, 0
    wf = None if dry_run else open(work / 'rows.jsonl', 'a')
    try:
        for name, _size, data, safe in iter_members(cfg.archive, want):
            n_members += 1
            if not safe:
                unsafe.append(name)
                continue
            c = classify(cfg, name)
            if not c:
                continue
            split, kind, stem = c
            inv[split][kind][stem] = name
            if data is None:
                continue
            rec = analyze(cfg, data)
            rec.update(item_id=f'{split}/{stem}', split=split, stem=stem, annotation_member=name)
            wf.write(json.dumps(rec, sort_keys=True) + '\n')
            wf.flush()
            done[rec['item_id']] = rec
            n_new += 1
            if n_new % progress_every == 0:
                el = time.time() - t0
                print(f'[progress] new={n_new} members_seen={n_members} {n_new / el:.1f} ann/s', flush=True)
    finally:
        if wf:
            wf.close()
    el = time.time() - t0
    print(f'[scan] members={n_members} unsafe={len(unsafe)} new_annotations={n_new} '
          f'already_done={len(done) - n_new} elapsed={el:.1f}s', flush=True)
    if dry_run:
        for s in splits:
            a, i = inv[s]['ann'], inv[s]['img']
            print(f'[dry-run] {s}: annotations={len(a)} images={len(i)} paired={len(a.keys() & i.keys())}')
        return {'inventory': {s: {k: len(v) for k, v in inv[s].items()} for s in inv}}
    inv_out = {s: {k: dict(sorted(v.items())) for k, v in inv[s].items()} for s in inv}
    (work / 'inventory.json').write_text(json.dumps({'unsafe_members': unsafe, 'splits': inv_out}) + '\n')
    return finalize(cfg, splits, out, inv_out, unsafe, done)


# ---------------------------------------------------------------- outputs
def profile_fields(cfg):
    f = ['item_id', 'split', 'stem', 'annotation_member', 'image_member', 'img_width', 'img_height', 'n_objects']
    for t in cfg.targets:
        f += [f'{t}_{k}' for k in COUNT_KEYS] + [f'{t}_geom_area_pre_overlap', f'{t}_present',
                                                f'{t}_present_verified_only']
    return f + ['n_targets_present', 'targets_present', 'profiling_mode', 'presence_basis', 'status']


def _write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n', extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def finalize(cfg, splits, out, inv, unsafe, done):
    T = list(cfg.targets)
    rows, errors = [], []
    split_stats, labels = {}, Counter()
    sev_codes = Counter()
    for name in unsafe:
        errors.append({'code': 'unsafe_member_name', 'severity': 'warning', 'detail': name})
    for s in splits:
        anns, imgs = inv[s]['ann'], inv[s]['img']
        st = Counter(annotations=len(anns), images=len(imgs), stem_paired=len(anns.keys() & imgs.keys()))
        for stem in sorted(anns):
            iid, img = f'{s}/{stem}', imgs.get(stem)
            base = {'item_id': iid, 'split': s, 'stem': stem, 'annotation_member': anns[stem],
                    'image_member': img or ''}
            rec = done.get(iid)
            if rec is None:
                st['pending'] += 1
                continue
            for e in rec['errors']:
                errors.append({**base, **e})
            if img is None:
                st['missing_image'] += 1
                errors.append({**base, 'code': 'missing_image', 'severity': 'fatal',
                               'detail': 'no image member with matching stem'})
                continue
            if rec['status'] != 'ok':
                st['invalid_pairs_fatal'] += 1
                continue
            labels.update(rec['labels'])
            row = {**base, 'img_width': rec['img_width'], 'img_height': rec['img_height'],
                   'n_objects': rec['n_objects']}
            present = []
            for t in T:
                c = rec['counts'][t]
                for k in COUNT_KEYS:
                    row[f'{t}_{k}'] = c[k]
                row[f'{t}_geom_area_pre_overlap'] = f"{rec['areas'][t]:.2f}"
                row[f'{t}_present'] = int(c['polygons'] > 0)
                row[f'{t}_present_verified_only'] = int(c['verified'] > 0)
                if c['polygons'] > 0:
                    present.append(t)
            row.update(n_targets_present=len(present), targets_present=';'.join(present),
                       profiling_mode=MODE, presence_basis=BASIS, status='ok')
            rows.append(row)
            st['valid_pairs_profiled'] += 1
        for stem in sorted(imgs.keys() - anns.keys()):
            st['missing_annotation'] += 1
            errors.append({'item_id': f'{s}/{stem}', 'split': s, 'stem': stem, 'code': 'missing_annotation',
                           'severity': 'fatal', 'detail': 'no annotation member with matching stem',
                           'annotation_member': '', 'image_member': imgs[stem]})
        split_stats[s] = {k: st.get(k, 0) for k in ('images', 'annotations', 'stem_paired', 'valid_pairs_profiled',
                                                     'missing_image', 'missing_annotation',
                                                     'invalid_pairs_fatal', 'pending')}
    for e in errors:
        sev_codes[(e['severity'], e['code'])] += 1
    rows.sort(key=lambda r: r['item_id'])
    errors.sort(key=lambda e: (e.get('item_id', ''), e['code'], str(e.get('object_index', '')), e.get('detail', '')))

    pres = {t: [r for r in rows if r[f'{t}_present']] for t in T}
    polys = {t: {k: sum(r[f'{t}_{k}'] for r in rows) for k in COUNT_KEYS} for t in T}
    summary = {
        'source_id': cfg.source_id, 'profiling_mode': MODE, 'presence_basis': BASIS,
        'presence_definition': PRESENCE_DEFINITION, 'geometric_area_note': AREA_NOTE,
        'pixel_metrics': None, 'pixel_metrics_reason': PIXEL_METRICS_NOTE,
        'config': str(cfg.path), 'config_hash': cfg.config_hash, 'archive': str(cfg.archive),
        'target_source_labels': cfg.targets, 'splits_profiled': list(splits),
        'exclusions': {'deleted': f'{cfg.deleted_field} truthy' if cfg.deleted_field else None,
                       'not_drawable': f'{cfg.draw_field}=false' if cfg.draw_field else None},
        'complete': all(v['pending'] == 0 for v in split_stats.values()),
        'splits': split_stats,
        'overall': {
            'valid_pairs_profiled': len(rows),
            'images_with_class': {t: len(pres[t]) for t in T},
            'images_with_class_verified_only': {t: sum(r[f'{t}_present_verified_only'] for r in rows) for t in T},
            'images_with_any_target': sum(1 for r in rows if r['n_targets_present']),
            'images_with_no_target': sum(1 for r in rows if not r['n_targets_present']),
            'n_targets_histogram': dict(sorted(Counter(str(r['n_targets_present']) for r in rows).items())),
            'cooccurrence': {a: {b: sum(1 for r in rows if r[f'{a}_present'] and r[f'{b}_present'])
                                 for b in T} for a in T},
            'polygon_counts': polys,
            'polygons_per_image_where_present': {t: percentiles([r[f'{t}_polygons'] for r in pres[t]]) for t in T},
            'geom_area_pre_overlap_per_image_where_present':
                {t: percentiles([float(r[f'{t}_geom_area_pre_overlap']) for r in pres[t]]) for t in T},
            'error_counts': {f'{s}:{c}': n for (s, c), n in sorted(sev_codes.items())},
            'label_counts_non_deleted': dict(labels.most_common()),
        },
    }
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / 'dataset_profile.csv', profile_fields(cfg), rows)
    _write_csv(out / 'processing_errors.csv', ERROR_FIELDS, errors)
    (out / 'dataset_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


# ---------------------------------------------------------------- discovery candidates
def write_candidates(cfg, profile_dir, out_csv, classes=None, match='any', verified_only=False, min_polygons=1):
    """Filter dataset_profile.csv into a discovery candidate list (NOT QC-approved)."""
    classes = list(classes or cfg.targets)
    bad = [c for c in classes if c not in cfg.targets]
    if bad:
        raise ValueError(f'unknown classes {bad}; choose from {list(cfg.targets)}')
    if match not in ('any', 'all'):
        raise ValueError("match must be 'any' or 'all'")
    src = Path(profile_dir) / 'dataset_profile.csv'
    if not src.exists():
        raise FileNotFoundError(f'profile not found: {src}; run polygon-profile first')
    key = 'verified' if verified_only else 'polygons'
    out_rows = []
    with open(src, newline='') as f:
        for r in csv.DictReader(f):
            hit = [c for c in classes if int(r[f'{c}_{key}']) >= min_polygons]
            if not hit or (match == 'all' and len(hit) != len(classes)):
                continue
            row = {k: r[k] for k in ('item_id', 'split', 'stem', 'annotation_member', 'image_member')}
            for c in cfg.targets:
                row[f'{c}_polygons'], row[f'{c}_verified'] = r[f'{c}_polygons'], r[f'{c}_verified']
            row.update(matched_classes=';'.join(hit), profiling_mode=MODE, presence_basis=BASIS,
                       filter=f'classes={",".join(classes)};match={match};basis={key};min_polygons={min_polygons}',
                       review_status='unreviewed', qc_approved='false')
            out_rows.append(row)
    fields = ['item_id', 'split', 'stem', 'annotation_member', 'image_member']
    for c in cfg.targets:
        fields += [f'{c}_polygons', f'{c}_verified']
    fields += ['matched_classes', 'profiling_mode', 'presence_basis', 'filter', 'review_status', 'qc_approved']
    _write_csv(Path(out_csv), fields, out_rows)
    return len(out_rows)
