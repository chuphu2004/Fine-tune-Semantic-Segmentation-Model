"""Class-aware selection and safe selective extraction (MINING-003/004).

Selection consumes existing dataset_profile.csv files; it never rescans annotations.
Extraction reads only selected archive members and is blocked unless --execute is explicit.

Polygon sources require an explicit presence basis (D-026, refines D-021):
  eligible      -> {class}_present               (any eligible polygon; verified=1, 0 or unknown)
  verified_only -> {class}_present_verified_only (only polygons with verified=1)
Raster sources use pixel presence and reject a presence basis.
"""
from __future__ import annotations

import csv
import json
import os
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from .archive import iter_members, is_safe_name
from .polygon_config import load_polygon_config
from .config import load_config

TARGETS = ('traffic_light', 'rider', 'motorcycle', 'bicycle')
MANIFEST_FIELDS = [
    'selection_id', 'source_id', 'profiling_mode', 'presence_basis', 'split', 'item_id', 'stem',
    'image_member', 'annotation_member', 'matched_classes', 'selection_seed', 'selection_match',
    'review_status', 'qc_approved',
]
POLY_COUNT_KEYS = ('polygons', 'verified', 'unverified', 'verified_unknown')
# Raster manifests keep MANIFEST_FIELDS unchanged; polygon manifests append verification evidence.
POLYGON_MANIFEST_FIELDS = MANIFEST_FIELDS + ['verification_status'] + [
    f'{t}_{k}' for t in TARGETS for k in POLY_COUNT_KEYS]
# CLI option -> (manifest presence_basis, presence column template, count column that must be > 0)
PRESENCE_BASES = {
    'eligible': ('eligible_polygon', '{cls}_present', 'polygons'),
    'verified_only': ('verified_polygon', '{cls}_present_verified_only', 'verified'),
}
RASTER_BASIS = ('raster_pixel', '{cls}_present', None)
VERIFIED_SEMANTICS = (
    'The meaning of the IDD polygon `verified` field is not confirmed by official documentation. '
    'It is reported as evidence only; it is not a QC signal and does not approve any sample.')
ERROR_FIELDS = ['member', 'kind', 'code', 'detail']


class SelectionError(Exception):
    pass


def _read_rows(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def _cfg(path):
    try:
        return load_polygon_config(path)
    except Exception:
        return load_config(path)


def profile_mode(config_path):
    raw = Path(config_path).read_text()
    return 'polygon_annotation' if 'format: cityscapes_polygon_json' in raw else 'raster_pixel'


def _resolve_basis(mode, presence_basis):
    if mode != 'polygon_annotation':
        if presence_basis is not None:
            raise SelectionError(f'--presence-basis is only valid for polygon sources; raster sources use '
                                 f'pixel presence (got {presence_basis!r})')
        return RASTER_BASIS
    if presence_basis is None:
        raise SelectionError('polygon sources require an explicit --presence-basis: '
                             + ' or '.join(sorted(PRESENCE_BASES)))
    if presence_basis not in PRESENCE_BASES:
        raise SelectionError(f'unknown presence basis {presence_basis!r}; choose from {sorted(PRESENCE_BASES)}')
    return PRESENCE_BASES[presence_basis]


def _int(row, col):
    if col not in row:
        raise SelectionError(f'profile is missing required column {col!r}')
    try:
        return int(row[col] or 0)
    except (TypeError, ValueError):
        raise SelectionError(f'{row.get("item_id")}: non-integer value {row[col]!r} in {col!r}') from None


def _presence(row, cls, basis):
    _label, template, count_key = basis
    col = template.format(cls=cls)
    if col not in row:
        raise SelectionError(f'profile is missing required presence column {col!r}')
    present = str(row[col]) in ('1', 'true', 'True')
    if count_key is not None:
        counts = {k: _int(row, f'{cls}_{k}') for k in POLY_COUNT_KEYS}
        if present != (counts[count_key] > 0):
            raise SelectionError(f'{row.get("item_id")}: {col}={row[col]!r} disagrees with '
                                 f'{cls}_{count_key}={counts[count_key]}; profile is inconsistent')
    return present


def _verification(row, hits):
    """verified / unverified / unknown when one category exists over matched classes, else mixed."""
    present = [name for name, k in (('verified', 'verified'), ('unverified', 'unverified'),
                                    ('unknown', 'verified_unknown'))
               if sum(_int(row, f'{c}_{k}') for c in hits)]
    return present[0] if len(present) == 1 else ('mixed' if present else 'none')


def _write_csv(path, fields, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader(); w.writerows(rows)
    os.replace(tmp, path)


def select_candidates(config_path, profile_dir, out_dir, classes, match='any', seed=20261209,
                      per_class_limit=None, total_limit=None, split='train', presence_basis=None):
    """Select from an existing profile; returns the deduplicated manifest rows."""
    classes = list(dict.fromkeys(classes))
    bad = [c for c in classes if c not in TARGETS]
    if bad:
        raise SelectionError(f'unknown classes {bad}; available: {TARGETS}')
    if match not in ('any', 'all'):
        raise SelectionError("match must be 'any' or 'all'")
    if per_class_limit is not None and per_class_limit < 0:
        raise SelectionError('--per-class-limit must be >= 0')
    if total_limit is not None and total_limit < 0:
        raise SelectionError('--total-limit must be >= 0')
    mode = profile_mode(config_path)
    polygon = mode == 'polygon_annotation'
    basis = _resolve_basis(mode, presence_basis)
    label, template = basis[0], basis[1]
    source = _cfg(config_path)
    profile = Path(profile_dir) / 'dataset_profile.csv'
    if not profile.is_file():
        raise SelectionError(f'profile not found: {profile}')
    rows = [r for r in _read_rows(profile) if r.get('split') == split]
    eligible = []
    for r in rows:
        hits = [c for c in classes if _presence(r, c, basis)]
        if hits and (match == 'any' or len(hits) == len(classes)):
            eligible.append((r, hits))
    rng = random.Random(seed)
    # Sample independently per class, then union and apply deterministic total cap.
    chosen_ids = set()
    for cls in classes:
        pool = [(r, hits) for r, hits in eligible if cls in hits]
        pool.sort(key=lambda x: x[0]['item_id'])
        rng.shuffle(pool)
        if per_class_limit is not None:
            pool = pool[:per_class_limit]
        chosen_ids.update(r['item_id'] for r, _ in pool)
    by_id = {r['item_id']: (r, hits) for r, hits in eligible}
    selected = [(by_id[i][0], by_id[i][1]) for i in chosen_ids]
    selected.sort(key=lambda x: x[0]['item_id'])
    if total_limit is not None and len(selected) > total_limit:
        # A second seeded shuffle makes the total limit reproducible and independent of set order.
        order = list(selected); random.Random(seed + 1).shuffle(order)
        selected = sorted(order[:total_limit], key=lambda x: x[0]['item_id'])
    manifest = []
    for n, (r, hits) in enumerate(selected, 1):
        entry = {
            'selection_id': f'{source.source_id}:{n:06d}', 'source_id': source.source_id,
            'profiling_mode': mode, 'presence_basis': label,
            'split': r['split'], 'item_id': r['item_id'], 'stem': r['stem'],
            'image_member': r.get('image_member') or r.get('image_path', ''),
            'annotation_member': r.get('annotation_member') or r.get('mask_path', ''),
            'matched_classes': ';'.join(hits), 'selection_seed': seed,
            'selection_match': match, 'review_status': 'unreviewed', 'qc_approved': 'false',
        }
        if polygon:
            entry['verification_status'] = _verification(r, hits)
            entry.update({f'{t}_{k}': r.get(f'{t}_{k}', '') for t in TARGETS for k in POLY_COUNT_KEYS})
        manifest.append(entry)
    fields = POLYGON_MANIFEST_FIELDS if polygon else MANIFEST_FIELDS
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / 'selected_candidate_manifest.csv', fields, manifest)
    for cls in classes:
        cls_rows = [r for r in manifest if cls in r['matched_classes'].split(';')]
        _write_csv(out_dir / f'{cls}_candidates.csv', fields, cls_rows)
    hits_sel = [r['matched_classes'].split(';') for r in manifest]
    summary = {
        'source_id': source.source_id, 'profiling_mode': mode,
        'presence_basis': label, 'presence_basis_option': presence_basis,
        'presence_column': template.replace('{cls}', '{class}'),
        'split': split, 'classes': classes, 'match': match, 'seed': seed,
        'per_class_limit': per_class_limit, 'total_limit': total_limit,
        'eligible_rows_before_sampling': len(eligible), 'selected_unique_samples': len(manifest),
        'per_class_selected': {c: sum(c in h for h in hits_sel) for c in classes},
        'cooccurrence_selected': {a: {b: sum(a in h and b in h for h in hits_sel) for b in classes}
                                  for a in classes},
        'matched_class_count_histogram': dict(sorted(Counter(str(len(h)) for h in hits_sel).items())),
        'selection_note': (f'Polygon presence basis {presence_basis!r} ({label}); candidates are unreviewed '
                           'and not QC-approved.' if polygon else 'BDD uses raster pixel presence.'),
    }
    if polygon:
        summary['verification_status_counts'] = dict(sorted(Counter(
            r['verification_status'] for r in manifest).items()))
        summary['polygon_sums_selected'] = {
            c: {k: sum(_int(r, f'{c}_{k}') for r in manifest if c in r['matched_classes'].split(';'))
                for k in POLY_COUNT_KEYS} for c in classes}
        summary['verified_semantics'] = VERIFIED_SEMANTICS
    (out_dir / 'selection_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return manifest, summary


def _resolve_members(cfg, wanted):
    """Resolve profile paths to unique archive members, allowing archive-root prefixes."""
    wanted = set(wanted)
    found, sizes, names, unsafe = set(), {}, {}, []
    def matches_of(name):
        # Exact or '/'-aligned suffix match; O(path depth) per member instead of O(len(wanted)).
        parts = name.split('/')
        return sorted(s for s in ('/'.join(parts[i:]) for i in range(len(parts))) if s in wanted)
    # Metadata only: member bytes are not read during resolution.
    for name, size, _data, safe in iter_members(cfg.archive):
        if not safe:
            unsafe.append(name)
            continue
        matches = matches_of(name)
        if not matches:
            continue
        if len(matches) != 1:
            raise SelectionError(f'ambiguous archive member suffix for {name}: {matches}')
        key = matches[0]
        if key in found:
            raise SelectionError(f'multiple archive members match manifest path {key!r}')
        found.add(key); sizes[key] = size; names[key] = name
    return names, sizes, sorted(set(wanted) - found), sorted(set(unsafe))


def _disk_state(total_bytes):
    usage = shutil.disk_usage('.')
    return {'available_bytes': usage.free, 'selected_uncompressed_bytes': total_bytes,
            'estimated_remaining_bytes': usage.free - total_bytes,
            'sufficient': usage.free >= total_bytes}


def _output_conflicts(out_dir, kinds, sizes):
    """Detect kind conflicts, existing files with a different size, and case-only path collisions."""
    folder = {'image': 'images', 'annotation': 'annotations'}
    collisions, resumable, by_lower = [], 0, defaultdict(set)
    for key in sorted(kinds):
        ks = sorted(kinds[key])
        if len(ks) > 1:
            collisions.append({'member': key, 'kind': ';'.join(ks), 'code': 'kind_conflict',
                               'detail': 'same archive member listed as both image and annotation'})
        for kind in ks:
            rel = f'{folder[kind]}/{key}'
            by_lower[rel.lower()].add(rel)
            target = Path(out_dir) / 'extracted' / rel
            if target.exists():
                if key in sizes and target.is_file() and target.stat().st_size == sizes[key]:
                    resumable += 1
                else:
                    collisions.append({'member': key, 'kind': kind, 'code': 'existing_size_mismatch',
                                       'detail': str(target)})
    for variants in by_lower.values():
        if len(variants) > 1:
            collisions.append({'member': ';'.join(sorted(variants)), 'kind': '', 'code': 'case_conflict',
                               'detail': 'paths differ only by letter case; they collide on case-insensitive filesystems'})
    return collisions, resumable


def extraction_dry_run(config_path, manifest_path, out_dir):
    """Read archive metadata/data stream to calculate exact selected member sizes; writes no files."""
    manifest = _read_rows(manifest_path)
    if not manifest:
        return {'selected_unique_samples': 0, 'image_files': 0, 'annotation_files': 0,
                'image_uncompressed_bytes': 0, 'annotation_uncompressed_bytes': 0,
                **_disk_state(0), 'missing_members': [], 'unsafe_members': [], 'collisions': [],
                'resumable_existing': 0, 'presence_basis': [], 'verification_status_counts': {}}
    wanted, kinds = {}, defaultdict(set)
    for r in manifest:
        for kind, key in (('image', r['image_member']), ('annotation', r['annotation_member'])):
            if not key:
                raise SelectionError(f'{r["item_id"]}: missing {kind}_member')
            if not is_safe_name(key):
                raise SelectionError(f'unsafe archive member in manifest: {key}')
            wanted.setdefault(key, kind); kinds[key].add(kind)
    cfg = _cfg(config_path)
    names, sizes, missing, unsafe = _resolve_members(cfg, set(wanted))
    collisions, resumable = _output_conflicts(out_dir, kinds, sizes)
    img_bytes = sum(s for k, s in sizes.items() if 'image' in kinds[k])
    ann_bytes = sum(s for k, s in sizes.items() if 'annotation' in kinds[k])
    total = sum(sizes.values())
    state = _disk_state(total)
    return {'source_id': cfg.source_id, 'archive': str(cfg.archive),
            'presence_basis': sorted({r['presence_basis'] for r in manifest if r.get('presence_basis')}),
            'verification_status_counts': dict(sorted(Counter(
                r['verification_status'] for r in manifest if r.get('verification_status')).items())),
            'selected_unique_samples': len(manifest), 'image_files': sum(k == 'image' for k in wanted.values()),
            'annotation_files': sum(k == 'annotation' for k in wanted.values()),
            'image_uncompressed_bytes': img_bytes, 'annotation_uncompressed_bytes': ann_bytes,
            'selected_uncompressed_bytes': total, 'selected_uncompressed_mib': round(total / 2**20, 3),
            'available_bytes': state['available_bytes'], 'available_gib': round(state['available_bytes'] / 2**30, 3),
            'estimated_remaining_bytes': state['estimated_remaining_bytes'],
            'estimated_remaining_gib': round(state['estimated_remaining_bytes'] / 2**30, 3),
            'sufficient': state['sufficient'], 'missing_members': missing,
            'unsafe_members': sorted(set(unsafe)), 'collisions': collisions,
            'resumable_existing': resumable, 'dry_run': True,
            'note': 'No files were written. Extraction requires explicit --execute and sufficient capacity.'}


def extract_selected(config_path, manifest_path, out_dir, execute=False, resume=True):
    """Extract selected members safely. Without execute, performs metadata-only dry-run."""
    report = extraction_dry_run(config_path, manifest_path, out_dir)
    report_path = Path(out_dir) / 'extraction_dry_run.json'
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + '\n')
    if not execute:
        return report
    if not report['sufficient']:
        raise SelectionError('insufficient disk capacity; extraction stopped before writing files')
    if report['missing_members'] or report['unsafe_members']:
        raise SelectionError('archive member validation failed; extraction stopped before writing files')
    if report['collisions']:
        raise SelectionError(f'{len(report["collisions"])} output collision(s) found by dry-run; extraction '
                             f'stopped before writing files (see {report_path})')
    manifest = _read_rows(manifest_path); cfg = _cfg(config_path)
    dest = Path(out_dir) / 'extracted'
    dest.mkdir(parents=True, exist_ok=True)
    wanted = {}
    for r in manifest:
        wanted[r['image_member']] = ('images', r['image_member'])
        wanted[r['annotation_member']] = ('annotations', r['annotation_member'])
    names, sizes, missing, unsafe = _resolve_members(cfg, set(wanted))
    if missing or unsafe:
        raise SelectionError('archive member validation failed; extraction stopped before writing files')
    errors, extracted, skipped = [], [], []
    actual_names = set(names.values()); by_actual = {v: k for k, v in names.items()}
    for name, size, data, safe in iter_members(cfg.archive, lambda n: n in actual_names):
        if name not in actual_names: continue
        key = by_actual[name]
        kind = wanted[key][0]
        target = dest / kind / key
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if resume and target.stat().st_size == size:
                skipped.append(name); continue
            errors.append({'member': name, 'kind': kind, 'code': 'collision', 'detail': str(target)})
            continue
        target.write_bytes(data)
        if target.stat().st_size != size:
            errors.append({'member': name, 'kind': kind, 'code': 'size_mismatch', 'detail': str(target)})
        else:
            extracted.append(name)
    report.update({'dry_run': False, 'output_dir': str(dest), 'extracted_files': len(extracted),
                   'resumed_skips': len(skipped), 'errors': errors})
    report_path.write_text(json.dumps(report, indent=2) + '\n')
    _write_csv(Path(out_dir) / 'processing_errors.csv', ERROR_FIELDS, errors)
    return report
