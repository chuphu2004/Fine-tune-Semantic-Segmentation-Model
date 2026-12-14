"""Command-line interface: python -m profiler {profile,preview,summary,candidates,select,extract,harmonize,validate-batch} --help

The profiling mode is chosen from the config `format`:
  indexed_png              -> raster_pixel (pixel-level, unchanged BDD path)
  cityscapes_polygon_json  -> polygon_annotation (annotation-level, no rasterization)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from .archive import ArchiveError
from .config import ConfigError, load_config
from .polygon_config import POLYGON_FORMATS, load_polygon_config
from .preview import make_previews
from .scan import ResumeError, run_profile
from .selection import SelectionError, extract_selected, select_candidates

DEFAULT_OUT = Path('outputs/profiles')
DEFAULT_CAND = Path('outputs/candidates')
DEFAULT_SELECT = Path('outputs/selections')
DEFAULT_BATCH = Path('outputs/batches')


def build_parser():
    p = argparse.ArgumentParser(prog='python -m profiler',
                                description='CPU ground-truth profiler for segmentation sources '
                                            '(raster_pixel or polygon_annotation, chosen by config format).')
    sub = p.add_subparsers(dest='cmd', required=True)
    pr = sub.add_parser('profile', help='profile a source; write dataset_profile.csv, dataset_summary.json, processing_errors.csv')
    pr.add_argument('--config', required=True, help='source YAML, e.g. configs/sources/bdd100k_segmentation.yaml')
    pr.add_argument('--splits', nargs='+', help='splits to profile (default: policy.profile_splits)')
    pr.add_argument('--out', help='output directory (default: outputs/profiles/<source_id|output_id>)')
    pr.add_argument('--limit', type=int, help='process at most N pending items in this run; re-run to continue')
    pr.add_argument('--dry-run', action='store_true', help='discover and pair files only; write nothing')
    pr.add_argument('--allow-eval-splits', action='store_true',
                    help='permit splits outside policy.profile_splits (requires human approval)')
    pr.add_argument('--progress-every', type=int, default=500, help='progress print interval (items)')
    pv = sub.add_parser('preview', help='render per-class previews from an existing profile')
    pv.add_argument('--config', required=True, help='same source YAML used for profiling')
    pv.add_argument('--profile-dir', help='profile output directory (default: outputs/profiles/<id>)')
    pv.add_argument('--out', help='preview directory (default: <profile-dir>/previews)')
    pv.add_argument('--per-class', type=int, default=3, help='examples per target class')
    pv.add_argument('--max-width', type=int, default=640, help='max width of each half-panel in pixels')
    sm = sub.add_parser('summary', help='print key statistics from dataset_summary.json')
    sm.add_argument('--config', required=True)
    sm.add_argument('--profile-dir', help='profile output directory (default: outputs/profiles/<id>)')
    cd = sub.add_parser('candidates', help='polygon sources only: filter the profile into discovery_candidates.csv')
    cd.add_argument('--config', required=True)
    cd.add_argument('--profile-dir', help='profile output directory (default: outputs/profiles/<output_id>)')
    cd.add_argument('--out', help='CSV path (default: outputs/candidates/<output_id>/discovery_candidates.csv)')
    cd.add_argument('--classes', nargs='+', help='target classes (default: all)')
    cd.add_argument('--match', choices=['any', 'all'], default='any')
    cd.add_argument('--verified-only', action='store_true', help='count only verified=1 polygons')
    cd.add_argument('--min-polygons', type=int, default=1)
    sl = sub.add_parser('select', help='select candidates from an existing profile; never rescans annotations')
    sl.add_argument('--config', required=True)
    sl.add_argument('--profile-dir', required=True)
    sl.add_argument('--out', required=True, help='selection output directory')
    sl.add_argument('--classes', nargs='+', required=True)
    sl.add_argument('--match', choices=['any', 'all'], default='any')
    sl.add_argument('--seed', type=int, default=20261209)
    sl.add_argument('--per-class-limit', type=int)
    sl.add_argument('--total-limit', type=int)
    sl.add_argument('--split', default='train', help='only train is allowed by default')
    sl.add_argument('--presence-basis', choices=['eligible', 'verified_only'],
                    help='required for polygon sources, rejected for raster sources. eligible = any eligible '
                         'polygon ({class}_present); verified_only = verified=1 polygons only '
                         '({class}_present_verified_only)')
    ex = sub.add_parser('extract', help='dry-run or execute safe selective extraction from selected manifest')
    ex.add_argument('--config', required=True)
    ex.add_argument('--manifest', required=True, help='selected_candidate_manifest.csv')
    ex.add_argument('--out', required=True, help='extraction output directory')
    ex.add_argument('--dry-run', action='store_true', help='report exact sizes/capacity and write no files (default behavior)')
    ex.add_argument('--execute', action='store_true', help='actually extract after capacity and safety checks')
    ex.add_argument('--resume', action='store_true', default=True, help='skip existing files with matching size')
    hz = sub.add_parser('harmonize', help='dry-run or execute a selected train batch: extract, rasterize native '
                                          'masks, letterbox-harmonize to BDD size, validate and preview')
    hz.add_argument('--config', required=True, help='polygon source YAML')
    hz.add_argument('--manifest', required=True, help='selected_candidate_manifest.csv (train rows only)')
    hz.add_argument('--mapping', required=True, help='class mapping YAML, e.g. configs/mappings/idd_to_bdd100k19_v2.yaml')
    hz.add_argument('--batch-id', required=True, help='batch name; output goes to <out>/<batch-id>')
    hz.add_argument('--out', default=str(DEFAULT_BATCH), help='batch root directory (default: outputs/batches)')
    hz.add_argument('--dry-run', action='store_true', help='report sizes/capacity and write nothing (default behavior)')
    hz.add_argument('--execute', action='store_true', help='actually write the batch after safety checks')
    hz.add_argument('--no-harmonize', action='store_true', help='write native masks only; skip resize/letterbox')
    hz.add_argument('--no-previews', action='store_true', help='skip preview panels and contact sheets')
    vb = sub.add_parser('validate-batch', help='read-only check of files, hashes, sizes and label values in a batch')
    vb.add_argument('--batch-dir', required=True, help='e.g. outputs/batches/IDD_B001')
    ss = sub.add_parser('subsample', help='seeded quota-aware subsample of an existing selection manifest (no rescan)')
    ss.add_argument('--pool', required=True, help='existing selected_candidate_manifest.csv (train only)')
    ss.add_argument('--exclude', action='append', default=[], metavar='MANIFEST',
                    help='manifest whose item_ids are removed from the pool (repeatable)')
    ss.add_argument('--n', type=int, required=True, help='number of samples to draw')
    ss.add_argument('--seed', type=int, required=True, help='random seed (recorded in subsample_note.json)')
    ss.add_argument('--min-per-class', action='append', default=[], metavar='CLASS=N',
                    help='minimum samples containing CLASS (repeatable); rarest classes are filled first')
    ss.add_argument('--out', required=True, help='new empty selection dir, e.g. outputs/selections/idd_b002_quota')
    rp = sub.add_parser('report', help='read-only class-distribution report (tables, Markdown, optional charts)')
    g = rp.add_mutually_exclusive_group(required=True)
    g.add_argument('--batch-dir', help='harmonized batch dir with validation_report.csv (pixel stats)')
    g.add_argument('--selection', action='append', metavar='[LABEL=]MANIFEST',
                   help='selection manifest (repeatable; annotation-level counts)')
    rp.add_argument('--out', help='report dir (default outputs/reports/<batch_id> or outputs/reports/selections_<labels>)')
    rp.add_argument('--no-charts', action='store_true', help='skip PNG charts')
    rp.add_argument('--overwrite', action='store_true', help='replace existing report files in --out')
    return p


def _is_polygon(path):
    try:
        d = yaml.safe_load(Path(path).read_bytes())
    except (OSError, yaml.YAMLError):
        return False
    return isinstance(d, dict) and d.get('format') in POLYGON_FORMATS


def _print_summary(path):
    s = json.loads(Path(path).read_text())
    o = s.get('overall', {})
    keep = {k: s.get(k) for k in ('source_id', 'profiling_mode', 'presence_basis', 'complete', 'splits_profiled')}
    keep['splits'] = s.get('splits')
    for k in ('valid_pairs_profiled', 'images_with_class', 'images_with_class_verified_only', 'images_with_any_target',
              'images_with_no_target', 'n_targets_histogram', 'cooccurrence', 'polygon_counts', 'error_counts'):
        if k in o:
            keep[k] = o[k]
    print(json.dumps(keep, indent=2))


def _gate(cfg, splits, allow):
    gated = [s for s in splits if s not in cfg.profile_splits]
    if gated and cfg.eval_gated and not allow:
        print(f'error: splits {gated} are outside policy.profile_splits and require human approval; '
              'pass --allow-eval-splits once approved', file=sys.stderr)
        return False
    return True


def _polygon(a):
    from .polygon_preview import make_polygon_previews
    from .polygon_scan import run_polygon_profile, write_candidates
    cfg = load_polygon_config(a.config)
    pdir = Path(getattr(a, 'profile_dir', None) or DEFAULT_OUT / cfg.output_id)
    if a.cmd == 'profile':
        splits = a.splits or cfg.profile_splits
        if not _gate(cfg, splits, a.allow_eval_splits):
            return 2
        bad = [s for s in splits if s not in cfg.splits or not cfg.splits[s].annotations]
        if bad:
            print(f'error: splits {bad} are unknown or have no annotations', file=sys.stderr)
            return 2
        if a.limit is not None and a.limit < 0:
            print('error: --limit must be >= 0', file=sys.stderr)
            return 2
        out = Path(a.out) if a.out else DEFAULT_OUT / cfg.output_id
        res = run_polygon_profile(cfg, splits, out, limit=a.limit, dry_run=a.dry_run,
                                  progress_every=max(1, a.progress_every))
        if not a.dry_run:
            o = res['overall']
            fat = sum(v['invalid_pairs_fatal'] for v in res['splits'].values())
            print(f"[done] mode=polygon_annotation valid_pairs={o['valid_pairs_profiled']} "
                  f"any_target={o['images_with_any_target']} fatal={fat} complete={res['complete']} out={out}")
    elif a.cmd == 'preview':
        man = make_polygon_previews(cfg, pdir, a.out, per_class=max(1, a.per_class), max_width=max(32, a.max_width))
        bad = [m for m in man if not m['match']]
        if bad:
            print(f'warning: {len(bad)} previews disagree with profiled polygon counts or image size', file=sys.stderr)
            return 1
        print(f'[done] {len(man)} previews; all polygon recounts and image sizes match')
    elif a.cmd == 'summary':
        _print_summary(pdir / 'dataset_summary.json')
    else:
        if a.min_polygons < 1:
            print('error: --min-polygons must be >= 1', file=sys.stderr)
            return 2
        out = Path(a.out) if a.out else DEFAULT_CAND / cfg.output_id / 'discovery_candidates.csv'
        n = write_candidates(cfg, pdir, out, classes=a.classes, match=a.match,
                             verified_only=a.verified_only, min_polygons=a.min_polygons)
        print(f'[done] {n} discovery candidates (unreviewed, not QC-approved) -> {out}')
    return 0


def main(argv=None):
    a = build_parser().parse_args(argv)
    try:
        if a.cmd == 'select':
            if a.split != 'train':
                print('error: only --split train is allowed; evaluation splits are gated', file=sys.stderr)
                return 2
            manifest, summary = select_candidates(
                a.config, a.profile_dir, a.out, a.classes, match=a.match, seed=a.seed,
                per_class_limit=a.per_class_limit, total_limit=a.total_limit, split=a.split,
                presence_basis=a.presence_basis)
            print(f"[done] selected_unique_samples={len(manifest)} mode={summary['profiling_mode']} "
                  f"basis={summary['presence_basis']} out={a.out}")
            return 0
        if a.cmd == 'extract':
            if a.execute and a.dry_run:
                print('error: --dry-run and --execute are mutually exclusive', file=sys.stderr)
                return 2
            report = extract_selected(a.config, a.manifest, a.out, execute=a.execute, resume=a.resume)
            print(json.dumps(report, indent=2))
            if not a.execute:
                print('[dry-run] no selected dataset files were written')
            blocked = (not report.get('sufficient', True) or report.get('missing_members')
                       or report.get('unsafe_members') or report.get('collisions'))
            return 2 if blocked else 0
        if a.cmd == 'harmonize':
            from .batch import run_batch
            if a.execute and a.dry_run:
                print('error: --dry-run and --execute are mutually exclusive', file=sys.stderr)
                return 2
            report = run_batch(a.config, a.manifest, a.mapping, a.batch_id, a.out, execute=a.execute,
                               do_harmonize=not a.no_harmonize, previews=not a.no_previews)
            print(json.dumps(report, indent=2))
            if not a.execute:
                print('[dry-run] no batch files were written')
                blocked = (not report.get('sufficient', True) or report.get('missing_members')
                           or report.get('unsafe_members'))
                return 2 if blocked else 0
            c = report['counts']
            print(f"[done] batch={report['batch_id']} valid={c['valid']} warning={c['warning']} "
                  f"invalid={c['invalid']} harmonized={c['harmonized_pairs']} (unreviewed, not QC-approved)")
            return 0
        if a.cmd == 'validate-batch':
            from .batch import validate_batch
            res = validate_batch(a.batch_dir)
            print(json.dumps(res, indent=2))
            return 0 if res['invalid'] == 0 else 1
        if a.cmd == 'subsample':
            from .subsample import parse_quotas, quota_subsample
            rows, note = quota_subsample(a.pool, a.out, a.n, a.seed, parse_quotas(a.min_per_class), a.exclude)
            keep = ('n', 'seed', 'excluded_rows', 'quota_order', 'quota_steps', 'class_counts_pool_available',
                    'class_counts_selected', 'manifest_sha256')
            print(json.dumps({k: note[k] for k in keep}, indent=2))
            print(f'[done] subsample={len(rows)} out={a.out} (unreviewed, not QC-approved)')
            return 0
        if a.cmd == 'report':
            from .report import build_batch_report, build_selection_report
            charts = not a.no_charts
            if a.batch_dir:
                res = build_batch_report(a.batch_dir, a.out, charts=charts, overwrite=a.overwrite)
            else:
                res = build_selection_report(a.selection, a.out, charts=charts, overwrite=a.overwrite)
            for w in res['warnings']:
                print(f'warning: {w}', file=sys.stderr)
            bad = res['mismatches']
            print(f"[done] report out={res['out_dir']} files={len(res['files'])} mismatches={len(bad)}")
            if bad:
                print(json.dumps(bad[:10], indent=2), file=sys.stderr)
                return 1
            return 0
        if _is_polygon(a.config):
            return _polygon(a)
        cfg = load_config(a.config)
        if a.cmd == 'profile':
            splits = a.splits or cfg.profile_splits
            if not _gate(cfg, splits, a.allow_eval_splits):
                return 2
            if a.limit is not None and a.limit < 0:
                print('error: --limit must be >= 0', file=sys.stderr)
                return 2
            out = Path(a.out) if a.out else DEFAULT_OUT / cfg.source_id
            res = run_profile(cfg, splits, out, limit=a.limit, dry_run=a.dry_run,
                              progress_every=max(1, a.progress_every))
            if not a.dry_run:
                o = res['overall']
                v, anyt, fat, pend = o['valid_pairs_profiled'], o['images_with_any_target'], o['invalid_pairs_fatal'], o['pending']
                print(f'[done] valid_pairs={v} any_target={anyt} fatal={fat} pending={pend} complete={pend == 0} out={out}')
        elif a.cmd == 'preview':
            pdir = Path(a.profile_dir) if a.profile_dir else DEFAULT_OUT / cfg.source_id
            man = make_previews(cfg, pdir, a.out, per_class=max(1, a.per_class), max_width=max(32, a.max_width))
            bad = [m for m in man if not m['match']]
            if bad:
                print(f'warning: {len(bad)} previews disagree with profiled pixel counts', file=sys.stderr)
                return 1
            print(f'[done] {len(man)} previews; all pixel recounts match')
        elif a.cmd == 'summary':
            pdir = Path(a.profile_dir) if a.profile_dir else DEFAULT_OUT / cfg.source_id
            _print_summary(pdir / 'dataset_summary.json')
        else:
            print('error: candidates is only implemented for polygon_annotation sources', file=sys.stderr)
            return 2
        return 0
    except (ConfigError, ResumeError, SelectionError, ArchiveError, ValueError, FileNotFoundError) as e:
        print(f'error: {e}', file=sys.stderr)
        return 2
