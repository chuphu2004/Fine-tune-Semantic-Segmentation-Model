"""Seeded, quota-aware subsample of an existing selection manifest.

Consumes a selection manifest (no annotation rescan). Rarest target classes are
filled first up to their --min-per-class quota, then remaining slots are filled
by a seeded shuffle of the unpicked pool. Output is unreviewed, not QC-approved.
"""
import csv
import hashlib
import json
import random
from pathlib import Path

from .selection import TARGETS, SelectionError

REQUIRED = ('item_id', 'split', 'matched_classes')


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _read(path):
    p = Path(path)
    if not p.is_file():
        raise SelectionError(f'manifest not found: {p}')
    with open(p, newline='') as f:
        r = csv.DictReader(f)
        fields = r.fieldnames or []
        missing = [c for c in REQUIRED if c not in fields]
        if missing:
            raise SelectionError(f'{p}: missing columns {missing}')
        return fields, list(r)


def _classes(row):
    return {c for c in (row.get('matched_classes') or '').split(';') if c}


def parse_quotas(specs):
    q = {}
    for s in specs or []:
        if '=' not in s:
            raise SelectionError(f'bad quota {s!r}; use class=N')
        k, v = s.split('=', 1)
        if k not in TARGETS:
            raise SelectionError(f'unknown class {k!r}; expected one of {TARGETS}')
        if k in q:
            raise SelectionError(f'duplicate quota for {k}')
        try:
            n = int(v)
        except ValueError:
            raise SelectionError(f'quota for {k} must be an integer') from None
        if n < 0:
            raise SelectionError(f'quota for {k} must be >= 0')
        q[k] = n
    return q


def quota_subsample(pool, out_dir, n, seed, quotas=None, excludes=()):
    if n < 1:
        raise SelectionError('--n must be >= 1')
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise SelectionError(f'output dir {out} is not empty; choose a new --out')
    quotas = quotas or {}
    fields, rows = _read(pool)
    ids = [r['item_id'] for r in rows]
    if len(ids) != len(set(ids)):
        raise SelectionError(f'{pool}: duplicate item_id values')
    bad = sorted({r['split'] for r in rows} - {'train'})
    if bad:
        raise SelectionError(f'{pool}: non-train splits {bad} are gated')
    excl_ids, excl_meta = set(), []
    for e in excludes:
        _, er = _read(e)
        excl_ids |= {r['item_id'] for r in er}
        excl_meta.append({'path': str(e), 'sha256': _sha256(e), 'rows': len(er)})
    avail = [r for r in rows if r['item_id'] not in excl_ids]
    if n > len(avail):
        raise SelectionError(f'--n {n} exceeds available pool {len(avail)}')
    pool_counts = {c: sum(c in _classes(r) for r in avail) for c in TARGETS}
    for c, k in quotas.items():
        if k > pool_counts[c]:
            raise SelectionError(f'quota {c}={k} infeasible; pool has {pool_counts[c]}')
    rng = random.Random(seed)
    avail.sort(key=lambda r: r['item_id'])
    order = sorted(quotas, key=lambda c: (pool_counts[c], c))
    picked, steps = {}, []
    for c in order:
        have = sum(c in _classes(r) for r in picked.values())
        need = quotas[c] - have
        cands = [r for r in avail if r['item_id'] not in picked and c in _classes(r)]
        rng.shuffle(cands)
        take = cands[:max(0, need)]
        if len(picked) + len(take) > n:
            raise SelectionError(f'quotas cannot be met within --n {n} (stuck at {c})')
        for r in take:
            picked[r['item_id']] = r
        steps.append({'class': c, 'quota': quotas[c], 'already_covered': have, 'added': len(take)})
    rest = [r for r in avail if r['item_id'] not in picked]
    rng.shuffle(rest)
    for r in rest[:n - len(picked)]:
        picked[r['item_id']] = r
    final = sorted(picked.values(), key=lambda r: r['item_id'])
    sel_counts = {c: sum(c in _classes(r) for r in final) for c in TARGETS}
    out.mkdir(parents=True, exist_ok=True)
    man = out / 'selected_candidate_manifest.csv'
    with open(man, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(final)
    note = {
        'pool': str(pool), 'pool_sha256': _sha256(pool), 'pool_rows': len(rows),
        'excludes': excl_meta, 'excluded_rows': len(rows) - len(avail),
        'n': n, 'seed': seed, 'quotas': quotas, 'quota_order': order, 'quota_steps': steps,
        'class_counts_pool_available': pool_counts, 'class_counts_selected': sel_counts,
        'manifest_sha256': _sha256(man),
        'note': 'class distribution intentionally differs from source (quota sampling); '
                'unreviewed, not QC-approved',
    }
    (out / 'subsample_note.json').write_text(json.dumps(note, indent=2))
    return final, note
