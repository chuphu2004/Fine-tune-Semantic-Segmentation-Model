"""Per-image ground-truth profiling with resume support.

One mask is loaded at a time. Raw per-item results are appended to
<out>/_work/rows.csv and errors.csv; final outputs are rebuilt from them.
"""
from __future__ import annotations

import csv
import json
import os
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

FATAL_CODES = {'unreadable_mask', 'unreadable_image', 'mask_mode_mismatch', 'mask_shape_mismatch', 'size_mismatch'}
ERROR_FIELDS = ['item_id', 'split', 'stem', 'code', 'severity', 'detail', 'image_path', 'mask_path']


class ResumeError(Exception):
    pass


def read_csv(path):
    path = Path(path)
    if not path.exists():
        return []
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def row_fields(cfg):
    f = ['item_id', 'split', 'stem', 'image_path', 'mask_path', 'width', 'height',
         'total_pixels', 'ignore_pixels', 'valid_pixels']
    for t in cfg.targets:
        f += [f'{t}_pixels', f'{t}_ratio', f'{t}_present']
    return f + ['n_targets_present', 'targets_present', 'unexpected_values', 'status']


def _rel(cfg, path):
    try:
        return Path(path).relative_to(cfg.root).as_posix()
    except ValueError:
        return Path(path).as_posix()


def _index(directory, suffix):
    if directory is None or not Path(directory).is_dir():
        raise FileNotFoundError(f'directory not found: {directory}')
    out = {}
    for e in os.scandir(directory):
        if e.is_file() and e.name.endswith(suffix) and not e.name.startswith('.'):
            out[e.name[: -len(suffix)]] = Path(e.path)
    return out


def discover(cfg, split):
    spec = cfg.splits[split]
    if spec.masks is None:
        raise ValueError(f'split {split!r} has no annotations configured; cannot profile ground truth')
    imgs = _index(spec.images, cfg.image_suffix)
    masks = _index(spec.masks, cfg.mask_suffix)
    both = sorted(imgs.keys() & masks.keys())
    return {
        'n_images': len(imgs), 'n_annotations': len(masks),
        'pairs': [(s, imgs[s], masks[s]) for s in both],
        'missing_mask': [(s, imgs[s]) for s in sorted(imgs.keys() - masks.keys())],
        'missing_image': [(s, masks[s]) for s in sorted(masks.keys() - imgs.keys())],
    }


def analyze(cfg, split, stem, ip, mp):
    """Return (row or None, [(code, detail)]). Row is None when the pair is invalid."""
    try:
        with Image.open(mp) as m:
            m.load()
            mode = m.mode
            arr = np.asarray(m)
    except Exception as e:
        return None, [('unreadable_mask', f'{type(e).__name__}: {e}')]
    if mode != cfg.mask_mode:
        return None, [('mask_mode_mismatch', f'mode={mode} expected={cfg.mask_mode}')]
    h, w = arr.shape[:2]
    if cfg.width and cfg.height and (w, h) != (cfg.width, cfg.height):
        return None, [('mask_shape_mismatch', f'mask={w}x{h} expected={cfg.width}x{cfg.height}')]
    try:
        with Image.open(ip) as im:
            isz = im.size
    except Exception as e:
        return None, [('unreadable_image', f'{type(e).__name__}: {e}')]
    if isz != (w, h):
        return None, [('size_mismatch', f'image={isz[0]}x{isz[1]} mask={w}x{h}')]
    counts = np.bincount(arr.ravel(), minlength=256)
    errs = []
    unexpected = []
    if cfg.allowed_values is not None:
        unexpected = [int(v) for v in np.nonzero(counts)[0] if int(v) not in cfg.allowed_values]
        if unexpected:
            errs.append(('unexpected_values', 'values=' + '|'.join(map(str, unexpected))))
    total = int(h * w)
    ign = int(counts[cfg.ignore_value]) if cfg.ignore_value is not None else 0
    row = {'item_id': f'{split}/{stem}', 'split': split, 'stem': stem,
           'image_path': _rel(cfg, ip), 'mask_path': _rel(cfg, mp),
           'width': w, 'height': h, 'total_pixels': total,
           'ignore_pixels': ign, 'valid_pixels': total - ign}
    present = []
    for t, v in cfg.targets.items():
        px = int(counts[v])
        row[f'{t}_pixels'] = px
        row[f'{t}_ratio'] = f'{px / total:.8f}'
        row[f'{t}_present'] = int(px > 0)
        if px > 0:
            present.append(t)
    row['n_targets_present'] = len(present)
    row['targets_present'] = '|'.join(present)
    row['unexpected_values'] = '|'.join(map(str, unexpected))
    row['status'] = 'warning' if errs else 'ok'
    return row, errs


def _repair(path, header):
    """Create the file with a header, or drop a half-written last line and check the header."""
    if not path.exists() or path.stat().st_size == 0:
        with open(path, 'w', newline='') as f:
            csv.writer(f).writerow(header)
        return
    data = path.read_bytes()
    if not data.endswith(b'\n'):
        cut = data.rfind(b'\n') + 1
        with open(path, 'r+b') as f:
            f.truncate(cut)
        if cut == 0:
            _repair(path, header)
            return
    with open(path, newline='') as f:
        first = next(csv.reader(f), None)
    if first != header:
        raise ResumeError(f'{path}: header does not match current schema; use a new --out directory')


class WorkStore:
    def __init__(self, work_dir, cfg, fields):
        self.dir = Path(work_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.rows_path = self.dir / 'rows.csv'
        self.errs_path = self.dir / 'errors.csv'
        state_path = self.dir / 'state.json'
        state = {'source_id': cfg.source_id, 'config_hash': cfg.config_hash, 'fields': fields}
        if state_path.exists():
            old = json.loads(state_path.read_text())
            for k in state:
                if old.get(k) != state[k]:
                    raise ResumeError(f'work state in {self.dir} was created with a different {k}; '
                                      'use a new --out (or remove the old output directory) to start fresh')
        else:
            state_path.write_text(json.dumps(state, indent=2))
        _repair(self.rows_path, fields)
        _repair(self.errs_path, ERROR_FIELDS)
        self.done = {r['item_id'] for r in read_csv(self.rows_path)}
        self.done |= {e['item_id'] for e in read_csv(self.errs_path) if e['code'] in FATAL_CODES}
        self._rf = open(self.rows_path, 'a', newline='')
        self._ef = open(self.errs_path, 'a', newline='')
        self._rw = csv.DictWriter(self._rf, fieldnames=fields)
        self._ew = csv.DictWriter(self._ef, fieldnames=ERROR_FIELDS)

    def write(self, row, errors, base):
        # errors first: a crash before the row is written only causes a re-analysis (deduplicated later)
        for code, detail in errors:
            sev = 'fatal' if code in FATAL_CODES else 'warning'
            self._ew.writerow({**base, 'code': code, 'severity': sev, 'detail': detail})
        self._ef.flush()
        if row is not None:
            self._rw.writerow(row)
            self._rf.flush()

    def close(self):
        self._rf.close()
        self._ef.close()


def run_profile(cfg, splits, out_dir, limit=None, dry_run=False, progress_every=500, log=print):
    for s in splits:
        if s not in cfg.splits:
            raise ValueError(f'unknown split {s!r}; available: {sorted(cfg.splits)}')
    disc = {s: discover(cfg, s) for s in splits}
    for s, d in disc.items():
        n_i, n_a, n_p = d['n_images'], d['n_annotations'], len(d['pairs'])
        n_mm, n_mi = len(d['missing_mask']), len(d['missing_image'])
        log(f'[discover] {s}: images={n_i} annotations={n_a} paired={n_p} missing_mask={n_mm} missing_image={n_mi}')
    if dry_run:
        log('[dry-run] no files written')
        return {'dry_run': True}
    out_dir = Path(out_dir)
    store = WorkStore(out_dir / '_work', cfg, row_fields(cfg))
    pending = [(s, st, ip, mp) for s in splits for st, ip, mp in disc[s]['pairs'] if f'{s}/{st}' not in store.done]
    log(f'[resume] already_done={len(store.done)} pending={len(pending)}')
    if limit is not None:
        pending = pending[:limit]
    t0 = time.time()
    try:
        for i, (s, st, ip, mp) in enumerate(pending, 1):
            row, errs = analyze(cfg, s, st, ip, mp)
            base = {'item_id': f'{s}/{st}', 'split': s, 'stem': st,
                    'image_path': _rel(cfg, ip), 'mask_path': _rel(cfg, mp)}
            store.write(row, errs, base)
            if i % progress_every == 0 or i == len(pending):
                rate = i / max(time.time() - t0, 1e-9)
                log(f'[profile] {i}/{len(pending)} ({rate:.1f} items/s)')
    finally:
        store.close()
    return finalize(cfg, splits, disc, out_dir)


def _dist(vals):
    if not vals:
        return {'n': 0}
    a = np.asarray(vals, dtype=float)
    q = np.percentile(a, [5, 25, 50, 75, 95])
    return {'n': int(a.size), 'min': float(a.min()), 'p5': float(q[0]), 'p25': float(q[1]),
            'p50': float(q[2]), 'p75': float(q[3]), 'p95': float(q[4]),
            'max': float(a.max()), 'mean': float(a.mean())}


def _block(cfg, rows, n_images, n_ann, n_paired, n_mm, n_mi, n_fatal, n_pending):
    T = list(cfg.targets)
    pres = {t: [r for r in rows if int(r[f'{t}_present'])] for t in T}
    b = {'images': n_images, 'annotations': n_ann, 'stem_paired': n_paired,
         'valid_pairs_profiled': len(rows), 'missing_mask': n_mm, 'missing_image': n_mi,
         'invalid_pairs_fatal': n_fatal, 'pending': n_pending,
         'items_with_warnings': sum(r['status'] == 'warning' for r in rows),
         'images_with_class': {t: len(pres[t]) for t in T},
         'images_with_any_target': sum(int(r['n_targets_present']) > 0 for r in rows)}
    b['cooccurrence'] = {a: {c: sum(1 for r in pres[a] if int(r[f'{c}_present'])) for c in T} for a in T}
    combos = Counter(r['targets_present'] or '(none)' for r in rows)
    b['combinations'] = dict(sorted(combos.items(), key=lambda kv: (-kv[1], kv[0])))
    hist = Counter(int(r['n_targets_present']) for r in rows)
    b['n_targets_present_hist'] = {str(k): v for k, v in sorted(hist.items())}
    b['pixel_count_distribution_present'] = {t: _dist([int(r[f'{t}_pixels']) for r in pres[t]]) for t in T}
    b['pixel_ratio_distribution_present'] = {t: _dist([float(r[f'{t}_ratio']) for r in pres[t]]) for t in T}
    return b


def _write_csv(path, fields, rows):
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def finalize(cfg, splits, disc, out_dir):
    out_dir = Path(out_dir)
    work = out_dir / '_work'
    rows, seen = [], set()
    for r in read_csv(work / 'rows.csv'):
        if r['split'] in splits and r['item_id'] not in seen:
            seen.add(r['item_id'])
            rows.append(r)
    rows.sort(key=lambda r: (r['split'], r['stem']))
    errs, eseen = [], set()
    for e in read_csv(work / 'errors.csv'):
        key = (e['item_id'], e['code'])
        if e['split'] in splits and key not in eseen:
            eseen.add(key)
            errs.append(e)
    for s in splits:
        for st, ip in disc[s]['missing_mask']:
            errs.append({'item_id': f'{s}/{st}', 'split': s, 'stem': st, 'code': 'missing_mask', 'severity': 'pair',
                         'detail': 'no annotation with matching stem', 'image_path': _rel(cfg, ip), 'mask_path': ''})
        for st, mp in disc[s]['missing_image']:
            errs.append({'item_id': f'{s}/{st}', 'split': s, 'stem': st, 'code': 'missing_image', 'severity': 'pair',
                         'detail': 'no image with matching stem', 'image_path': '', 'mask_path': _rel(cfg, mp)})
    errs.sort(key=lambda e: (e['split'], e['stem'], e['code']))
    fatal_ids = {e['item_id'] for e in errs if e['code'] in FATAL_CODES}
    by_split = {}
    for s in splits:
        d = disc[s]
        srows = [r for r in rows if r['split'] == s]
        sf = {i for i in fatal_ids if i.startswith(s + '/')}
        done = {r['item_id'] for r in srows} | sf
        pend = sum(1 for st, _, _ in d['pairs'] if f'{s}/{st}' not in done)
        by_split[s] = _block(cfg, srows, d['n_images'], d['n_annotations'], len(d['pairs']),
                             len(d['missing_mask']), len(d['missing_image']), len(sf), pend)

    def tot(k):
        return sum(by_split[s][k] for s in splits)

    overall = _block(cfg, rows, tot('images'), tot('annotations'), tot('stem_paired'), tot('missing_mask'),
                     tot('missing_image'), tot('invalid_pairs_fatal'), tot('pending'))
    summary = {
        'source_id': cfg.source_id,
        'config_file': cfg.path.name,
        'config_hash': cfg.config_hash,
        'generated_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'splits_profiled': list(splits),
        'targets': cfg.targets,
        'presence_rule': 'class present if >= 1 mask pixel equals its mapped value; no threshold applied',
        'ratio_denominator': 'total_pixels = width*height (ignore pixels included)',
        'complete': overall['pending'] == 0,
        'error_counts_by_code': dict(sorted(Counter(e['code'] for e in errs).items())),
        'overall': overall,
        'by_split': by_split,
    }
    _write_csv(out_dir / 'dataset_profile.csv', row_fields(cfg), rows)
    _write_csv(out_dir / 'processing_errors.csv', ERROR_FIELDS, errs)
    tmp = out_dir / 'dataset_summary.json.tmp'
    tmp.write_text(json.dumps(summary, indent=2))
    os.replace(tmp, out_dir / 'dataset_summary.json')
    return summary
