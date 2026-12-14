"""Read-only class-distribution reports (tables, JSON, Markdown, optional charts).

batch mode     : reads <batch>/validation_report.csv + batch_summary.json; never writes in the batch dir.
selection mode : reads one or more selected_candidate_manifest.csv files; no annotation rescan.

Charts need matplotlib (optional). Without it, charts are skipped with a warning.
Reports describe data only; they are not QC approval.
"""
import csv
import json
import os
import statistics
import tempfile
from collections import Counter
from pathlib import Path

from .selection import TARGETS

DEFAULT_REPORTS = Path('outputs/reports')
BDD19 = ('road', 'sidewalk', 'building', 'wall', 'fence', 'pole', 'traffic_light', 'traffic_sign',
         'vegetation', 'terrain', 'sky', 'person', 'rider', 'car', 'truck', 'bus', 'train',
         'motorcycle', 'bicycle')
TARGET_IDS = {'traffic_light': 6, 'rider': 12, 'motorcycle': 17, 'bicycle': 18}
INCLUDED = ('valid', 'warning')
BATCH_FILES = ('class_pixel_stats.csv', 'target_class_stats.csv', 'target_cooccurrence.csv',
               'report_summary.json', 'REPORT.md', 'class_pixel_share.png', 'target_presence.png',
               'target_pixels_boxplot.png', 'target_cooccurrence.png')
SEL_FILES = ('selection_class_table.csv', 'selection_cooccurrence.csv', 'report_summary.json',
             'REPORT.md', 'selection_class_images.png')
TOL_PX = 1.0


class ReportError(ValueError):
    pass


def _int(v):
    if v in (None, ''):
        return 0
    try:
        return int(v)
    except ValueError:
        return int(float(v))


def _classes(row):
    return {c for c in (row.get('matched_classes') or '').split(';') if c}


def _ratio(a, b):
    return round(a / b, 6) if b else ''


def _prepare_out(out, known, overwrite, forbid=None):
    out = Path(out)
    if forbid is not None:
        o, f = out.resolve(), Path(forbid).resolve()
        if o == f or f in o.parents:
            raise ReportError(f'refusing to write a report inside the batch dir {f}')
    if out.exists():
        if not out.is_dir():
            raise ReportError(f'{out} exists and is not a directory')
        if any(out.iterdir()):
            if not overwrite:
                raise ReportError(f'output dir {out} is not empty; pass --overwrite to replace report files')
            for name in known:  # only known report names are replaced; other files are untouched
                p = out / name
                if p.is_file():
                    p.unlink()
    out.mkdir(parents=True, exist_ok=True)
    return out


def _atomic(path, write_fn, mode='w'):
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix='.tmp_', suffix=path.suffix)
    os.close(fd)
    try:
        write_fn(tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _write_csv(path, fields, rows):
    def w(tmp):
        with open(tmp, 'w', newline='') as f:
            d = csv.DictWriter(f, fieldnames=fields)
            d.writeheader()
            d.writerows(rows)
    _atomic(path, w)


def _write_text(path, text):
    def w(tmp):
        Path(tmp).write_text(text)
    _atomic(path, w)


def _plt():
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        return None


def _save(plt, fig, path):
    def w(tmp):
        fig.savefig(tmp, dpi=120, bbox_inches='tight', format='png')
    _atomic(path, w)
    plt.close(fig)


def _md_table(fields, rows):
    lines = ['| ' + ' | '.join(fields) + ' |', '|' + '---|' * len(fields)]
    lines += ['| ' + ' | '.join(str(r.get(k, '')) for k in fields) + ' |' for r in rows]
    return '\n'.join(lines)


# --------------------------------------------------------------------------- batch mode

def build_batch_report(batch_dir, out_dir=None, charts=True, overwrite=False):
    bd = Path(batch_dir)
    vr, bs = bd / 'validation_report.csv', bd / 'batch_summary.json'
    for p in (vr, bs):
        if not p.is_file():
            raise ReportError(f'missing {p}')
    with open(vr, newline='') as f:
        r = csv.DictReader(f)
        fields, rows = r.fieldnames or [], list(r)
    summ = json.loads(bs.read_text())
    classes = [c[:-len('_px_output')] for c in fields if c.endswith('_px_output')]
    missing = [t for t in TARGETS if t not in classes] + [f'{c}_px_native' for c in classes
                                                          if f'{c}_px_native' not in fields]
    need = ('validation_status', 'matched_classes', 'output_width', 'output_height', 'new_width', 'new_height',
            'native_width', 'native_height', 'final_ignore_pixel_ratio', 'native_ignore_ratio')
    missing += [c for c in need if c not in fields]
    if not classes or missing:
        raise ReportError(f'{vr}: missing columns {missing or ["*_px_output"]}')
    if tuple(classes) != BDD19 or any(classes.index(t) != i for t, i in TARGET_IDS.items()):
        raise ReportError(f'{vr}: class columns {classes} do not match BDD100K 19-class trainId order; '
                          'train_id cannot be inferred')
    batch_id = summ.get('batch_id') or bd.name
    out = _prepare_out(out_dir or DEFAULT_REPORTS / batch_id, BATCH_FILES, overwrite, forbid=bd)

    status = Counter(r['validation_status'] for r in rows)
    inc = [r for r in rows if r['validation_status'] in INCLUDED]
    mism, native_mism = [], []
    t = Counter()
    for r in inc:
        sid = r.get('sample_id') or r.get('item_id')
        ow, oh, nw, nh = (_int(r[k]) for k in ('output_width', 'output_height', 'new_width', 'new_height'))
        area, img = ow * oh, nw * nh
        pad = area - img
        lab = sum(_int(r[f'{c}_px_output']) for c in classes)
        ign = area - lab
        exp = float(r['final_ignore_pixel_ratio']) * area
        if abs(ign - exp) > TOL_PX:
            mism.append({'sample_id': sid, 'check': 'output_ignore_ratio', 'derived': ign, 'reported': round(exp, 2)})
        if r.get('padding_ratio') not in (None, '') and abs(pad - float(r['padding_ratio']) * area) > TOL_PX:
            mism.append({'sample_id': sid, 'check': 'padding_ratio', 'derived': pad,
                         'reported': round(float(r['padding_ratio']) * area, 2)})
        if pad < 0 or ign - pad < 0:
            mism.append({'sample_id': sid, 'check': 'ignore_in_image_negative', 'padding': pad, 'ignore': ign})
        na = _int(r['native_width']) * _int(r['native_height'])
        nlab = sum(_int(r[f'{c}_px_native']) for c in classes)
        nexp = float(r['native_ignore_ratio']) * na
        if abs((na - nlab) - nexp) > TOL_PX:
            native_mism.append({'sample_id': sid, 'check': 'native_ignore_ratio', 'derived': na - nlab,
                                'reported': round(nexp, 2)})
        t.update(output_px=area, image_px=img, padding_px=pad, labeled_output_px=lab, ignore_output_px=ign,
                 ignore_in_image_px=ign - pad, native_px=na, labeled_native_px=nlab, ignore_native_px=na - nlab)
    counts = summ.get('counts') or {}
    for k in ('valid', 'warning', 'invalid'):
        if k in counts and counts[k] != status.get(k, 0):
            mism.append({'check': 'batch_summary_counts', 'status': k, 'batch_summary': counts[k],
                         'validation_report': status.get(k, 0)})

    class_rows, px_present = [], {}
    for tid, c in enumerate(classes):
        vals = [_int(r[f'{c}_px_output']) for r in inc]
        nat = sum(_int(r[f'{c}_px_native']) for r in inc)
        pres = [v for v in vals if v > 0]
        px_present[c] = pres
        class_rows.append({
            'train_id': tid, 'class': c, 'is_target': c in TARGETS, 'samples_present': len(pres),
            'presence_rate': _ratio(len(pres), len(inc)), 'output_px': sum(vals),
            'share_of_labeled_output': _ratio(sum(vals), t['labeled_output_px']),
            'share_of_image_area_excl_padding': _ratio(sum(vals), t['image_px']),
            'mean_px_per_present_sample': round(statistics.mean(pres), 1) if pres else '',
            'median_px_per_present_sample': statistics.median(pres) if pres else '',
            'native_px': nat, 'share_of_labeled_native': _ratio(nat, t['labeled_native_px'])})

    target_rows = []
    for c in TARGETS:
        intended = [r for r in inc if c in _classes(r)]
        present = [r for r in inc if _int(r[f'{c}_px_output']) > 0]
        row = {'class': c, 'train_id': TARGET_IDS[c], 'intended_samples': len(intended),
               'present_in_output': len(present),
               'intended_but_absent': sum(1 for r in intended if _int(r[f'{c}_px_output']) == 0),
               'present_not_intended': sum(1 for r in present if c not in _classes(r))}
        for k in ('native', 'survived', 'lost', 'occluded'):
            col = f'{c}_objects_{k}'
            row[f'objects_{k}'] = sum(_int(r.get(col)) for r in inc) if col in fields else ''
        target_rows.append(row)

    co_rows = []
    for a in TARGETS:
        row = {'class': a}
        for b in TARGETS:
            row[b] = sum(1 for r in inc if _int(r[f'{a}_px_output']) > 0 and _int(r[f'{b}_px_output']) > 0)
        co_rows.append(row)

    cf = list(class_rows[0])
    tf = list(target_rows[0])
    _write_csv(out / 'class_pixel_stats.csv', cf, class_rows)
    _write_csv(out / 'target_class_stats.csv', tf, target_rows)
    _write_csv(out / 'target_cooccurrence.csv', ['class', *TARGETS], co_rows)

    warnings, chart_files = [], []
    if charts:
        plt = _plt()
        if plt is None:
            warnings.append('matplotlib not installed; charts skipped (pip install matplotlib)')
        else:
            chart_files = _batch_charts(plt, out, class_rows, target_rows, px_present, co_rows, batch_id)

    summary = {
        'mode': 'batch', 'batch_id': batch_id, 'batch_dir': str(bd), 'out_dir': str(out),
        'rows_total': len(rows), 'status_counts': dict(status), 'rows_included': len(inc),
        'included_statuses': list(INCLUDED), 'pixel_totals': dict(t),
        'ignore_breakdown': {'padding_share_of_output': _ratio(t['padding_px'], t['output_px']),
                             'ignore_in_image_share_of_image': _ratio(t['ignore_in_image_px'], t['image_px'])},
        'train_id_source': 'validation_report column order, verified against BDD100K 19-class order',
        'tolerance_px': TOL_PX, 'mismatches': mism, 'native_mismatches_informational': native_mism,
        'warnings': warnings, 'note': 'descriptive report only; unreviewed, not QC-approved'}
    files = ['class_pixel_stats.csv', 'target_class_stats.csv', 'target_cooccurrence.csv',
             'report_summary.json', 'REPORT.md', *chart_files]
    summary['files'] = files
    _write_text(out / 'report_summary.json', json.dumps(summary, indent=2))
    md = [f'# Class distribution report: {batch_id}', '',
          f'Rows: {len(rows)} ({dict(status)}); included in stats: {len(inc)} (status in {list(INCLUDED)}).',
          f"Padding share of output: {summary['ignore_breakdown']['padding_share_of_output']}; "
          f"ignore inside image: {summary['ignore_breakdown']['ignore_in_image_share_of_image']}.",
          f'Consistency mismatches: {len(mism)} (native, informational: {len(native_mism)}).', '',
          '## Target classes', '', _md_table(tf, target_rows), '',
          '## Target co-occurrence (samples, output mask)', '', _md_table(['class', *TARGETS], co_rows), '',
          '## All classes (output mask, padding excluded from image-area share)', '', _md_table(cf, class_rows), '',
          *[f'![{f}]({f})' for f in chart_files], '',
          '_Descriptive only. Not QC approval._', '']
    _write_text(out / 'REPORT.md', '\n'.join(md))
    return summary


def _batch_charts(plt, out, class_rows, target_rows, px_present, co_rows, batch_id):
    names = [r['class'] for r in class_rows]
    shares = [r['share_of_labeled_output'] or 0 for r in class_rows]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar(names, shares, color=['tab:red' if r['is_target'] else 'tab:gray' for r in class_rows])
    ax.set_ylabel('share of labeled output pixels')
    ax.set_title(f'{batch_id}: pixel share per class (targets in red)')
    ax.tick_params(axis='x', rotation=60)
    _save(plt, fig, out / 'class_pixel_share.png')

    fig, ax = plt.subplots(figsize=(7, 4))
    x = range(len(TARGETS))
    ax.bar([i - 0.2 for i in x], [r['intended_samples'] for r in target_rows], 0.4, label='intended (manifest)')
    ax.bar([i + 0.2 for i in x], [r['present_in_output'] for r in target_rows], 0.4, label='present in output mask')
    ax.set_xticks(list(x), TARGETS)
    ax.set_ylabel('samples')
    ax.legend()
    ax.set_title(f'{batch_id}: target samples')
    _save(plt, fig, out / 'target_presence.png')

    fig, ax = plt.subplots(figsize=(7, 4))
    data = [px_present[c] or [1] for c in TARGETS]
    ax.boxplot(data)
    ax.set_xticks(range(1, len(TARGETS) + 1), TARGETS)
    ax.set_yscale('log')
    ax.set_ylabel('output pixels per present sample (log)')
    ax.set_title(f'{batch_id}: target pixels per sample')
    _save(plt, fig, out / 'target_pixels_boxplot.png')

    fig, ax = plt.subplots(figsize=(5, 4))
    m = [[r[b] for b in TARGETS] for r in co_rows]
    im = ax.imshow(m, cmap='Blues')
    ax.set_xticks(range(len(TARGETS)), TARGETS, rotation=45)
    ax.set_yticks(range(len(TARGETS)), TARGETS)
    for i, row in enumerate(m):
        for j, v in enumerate(row):
            ax.text(j, i, v, ha='center', va='center', fontsize=8)
    fig.colorbar(im, ax=ax)
    ax.set_title(f'{batch_id}: co-occurrence (samples)')
    _save(plt, fig, out / 'target_cooccurrence.png')
    return ['class_pixel_share.png', 'target_presence.png', 'target_pixels_boxplot.png', 'target_cooccurrence.png']


# ----------------------------------------------------------------------- selection mode

def _parse_specs(specs):
    out, seen = [], set()
    for s in specs:
        if '=' in s:
            label, path = s.split('=', 1)
        else:
            path, label = s, Path(s).parent.name
        if not label or label in seen:
            raise ReportError(f'selection label {label!r} is empty or duplicated; use LABEL=PATH')
        seen.add(label)
        out.append((label, Path(path)))
    return out


def build_selection_report(specs, out_dir=None, charts=True, overwrite=False):
    sels = _parse_specs(specs)
    loaded = []
    for label, p in sels:
        if not p.is_file():
            raise ReportError(f'manifest not found: {p}')
        with open(p, newline='') as f:
            r = csv.DictReader(f)
            fields, rows = r.fieldnames or [], list(r)
        miss = [c for c in ('item_id', 'matched_classes') if c not in fields]
        if miss:
            raise ReportError(f'{p}: missing columns {miss}')
        loaded.append((label, p, fields, rows))
    out = _prepare_out(out_dir or DEFAULT_REPORTS / ('selections_' + '_'.join(l for l, _ in sels)),
                       SEL_FILES, overwrite)
    table, co, per_sel = [], [], {}
    for label, p, fields, rows in loaded:
        n = len(rows)
        per_sel[label] = {'path': str(p), 'rows': n, 'splits': dict(Counter(r.get('split', '') for r in rows)),
                          'duplicate_item_ids': n - len({r['item_id'] for r in rows})}
        for c in TARGETS:
            col = next((f for f in fields if f.startswith(c + '_') and 'polygon' in f), None)
            imgs = sum(1 for r in rows if c in _classes(r))
            table.append({'selection': label, 'class': c, 'images': imgs, 'image_rate': _ratio(imgs, n),
                          'polygons': sum(_int(r.get(col)) for r in rows) if col else '',
                          'polygon_column': col or ''})
        for a in TARGETS:
            row = {'selection': label, 'class': a}
            for b in TARGETS:
                row[b] = sum(1 for r in rows if {a, b} <= _classes(r))
            co.append(row)
    tf = ['selection', 'class', 'images', 'image_rate', 'polygons', 'polygon_column']
    _write_csv(out / 'selection_class_table.csv', tf, table)
    _write_csv(out / 'selection_cooccurrence.csv', ['selection', 'class', *TARGETS], co)
    warnings, chart_files = [], []
    if charts:
        plt = _plt()
        if plt is None:
            warnings.append('matplotlib not installed; charts skipped (pip install matplotlib)')
        else:
            fig, ax = plt.subplots(figsize=(8, 4))
            k = len(loaded)
            w = 0.8 / max(1, k)
            for i, (label, *_rest) in enumerate(loaded):
                ys = [next(r['images'] for r in table if r['selection'] == label and r['class'] == c) for c in TARGETS]
                ax.bar([j - 0.4 + w * (i + 0.5) for j in range(len(TARGETS))], ys, w, label=label)
            ax.set_xticks(range(len(TARGETS)), TARGETS)
            ax.set_ylabel('images with class (annotation-level)')
            ax.legend()
            ax.set_title('Target class images per selection')
            _save(plt, fig, out / 'selection_class_images.png')
            chart_files = ['selection_class_images.png']
    files = ['selection_class_table.csv', 'selection_cooccurrence.csv', 'report_summary.json', 'REPORT.md',
             *chart_files]
    summary = {'mode': 'selection', 'out_dir': str(out), 'selections': per_sel, 'mismatches': [],
               'warnings': warnings, 'files': files,
               'note': 'annotation-level presence from manifests (no rescan); not pixel metrics; not QC-approved'}
    _write_text(out / 'report_summary.json', json.dumps(summary, indent=2))
    md = ['# Selection class report', '', 'Annotation-level presence from `matched_classes`; not pixel metrics.', '',
          _md_table(tf, table), '', '## Co-occurrence (images)', '',
          _md_table(['selection', 'class', *TARGETS], co), '', *[f'![{f}]({f})' for f in chart_files], '',
          '_Descriptive only. Not QC approval._', '']
    _write_text(out / 'REPORT.md', '\n'.join(md))
    return summary
