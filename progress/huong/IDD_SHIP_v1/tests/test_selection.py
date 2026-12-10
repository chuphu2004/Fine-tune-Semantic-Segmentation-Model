"""Tests for profile-driven selection and safe extraction."""
import csv
import io
import json
import shutil
import tarfile
import tempfile
import unittest
from pathlib import Path

from profiler.cli import main
from profiler.selection import (MANIFEST_FIELDS, TARGETS, SelectionError, extract_selected,
                                extraction_dry_run, select_candidates)

CFG = '''source_id: s
format: cityscapes_polygon_json
archive: data.tar.gz
extracted_root: null
splits:
  train: {images: IMG/train, annotations: ANN/train}
  val: {images: IMG/val, annotations: ANN/val}
pairing: {image_suffix: _left.png, annotation_suffix: _ann.json}
annotation: {object_path: objects, class_field: label, polygon_field: polygon}
target_mapping:
  traffic_light: {source_label: traffic light}
  rider: {source_label: rider}
  motorcycle: {source_label: motorcycle}
  bicycle: {source_label: bicycle}
policy: {profile_splits: [train], val_test_requires_approval: true}
'''

RASTER_CFG = '''source_id: r
format: indexed_png
extracted_root: .
splits:
  train: {images: images/train, masks: labels/train}
pairing: {image_suffix: .jpg, mask_suffix: _train_id.png}
target_mapping: {traffic_light: 6, rider: 12, motorcycle: 17, bicycle: 18}
policy: {profile_splits: [train]}
'''

BASE = ['item_id', 'split', 'stem', 'annotation_member', 'image_member']
POLY_FIELDS = BASE + [f'{t}_{k}' for t in TARGETS for k in (
    'polygons', 'verified', 'unverified', 'verified_unknown', 'present', 'present_verified_only')]


def prow(stem, counts):
    """counts: {cls: (verified, unverified, verified_unknown)}; presence derived like polygon_scan."""
    r = {'item_id': f'train/{stem}', 'split': 'train', 'stem': stem,
         'annotation_member': f'ANN/train/{stem}_ann.json', 'image_member': f'IMG/train/{stem}_left.png'}
    for t in TARGETS:
        v, u, k = counts.get(t, (0, 0, 0)); n = v + u + k
        r.update({f'{t}_polygons': n, f'{t}_verified': v, f'{t}_unverified': u,
                  f'{t}_verified_unknown': k, f'{t}_present': int(n > 0),
                  f'{t}_present_verified_only': int(v > 0)})
    return r


def write_csv(path, fields, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)


def header(path):
    with open(path, newline='') as f:
        return next(csv.reader(f))


def by_stem(rows):
    return {r['stem']: r for r in rows}


class PolygonSelectionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        members = {
            'ANN/train/a_ann.json': b'{}', 'IMG/train/a_left.png': b'1234',
            'ANN/train/b_ann.json': b'{}', 'IMG/train/b_left.png': b'5678',
            'ANN/train/c_ann.json': b'{}', 'IMG/train/c_left.png': b'cc',
            'ANN/train/d_ann.json': b'{}', 'IMG/train/d_left.png': b'dd',
            'IMG/train/A_left.png': b'AA',
        }
        with tarfile.open(self.tmp / 'data.tar.gz', 'w:gz') as tf:
            for name, data in members.items():
                ti = tarfile.TarInfo(name); ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
        self.cfg = self.tmp / 'cfg.yaml'; self.cfg.write_text(CFG)
        self.profile = self.tmp / 'profile'; self.profile.mkdir()
        self.rows = [
            prow('a', {'traffic_light': (1, 1, 0), 'rider': (1, 0, 0)}),
            prow('b', {'rider': (1, 0, 0)}),
            prow('c', {'rider': (0, 2, 0)}),
            prow('d', {'bicycle': (0, 0, 1)}),
        ]
        write_csv(self.profile / 'dataset_profile.csv', POLY_FIELDS, self.rows)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def sel(self, classes, basis, name='sel', **kw):
        return select_candidates(self.cfg, self.profile, self.tmp / name, classes, presence_basis=basis, **kw)

    # --- presence basis contract ---
    def test_polygon_requires_presence_basis(self):
        with self.assertRaises(SelectionError):
            select_candidates(self.cfg, self.profile, self.tmp / 'sel', ['rider'])

    def test_unknown_presence_basis_rejected(self):
        with self.assertRaises(SelectionError):
            self.sel(['rider'], 'pixel')

    def test_verified_only_matches_previous_behavior(self):
        rows, summary = self.sel(['rider'], 'verified_only')
        self.assertEqual([r['stem'] for r in rows], ['a', 'b'])
        self.assertEqual({r['presence_basis'] for r in rows}, {'verified_polygon'})
        self.assertEqual(summary['presence_basis'], 'verified_polygon')
        self.assertEqual(summary['presence_basis_option'], 'verified_only')

    def test_eligible_includes_unverified_and_unknown(self):
        rows, _ = self.sel(['rider', 'bicycle', 'traffic_light'], 'eligible')
        s = by_stem(rows)
        self.assertEqual(sorted(s), ['a', 'b', 'c', 'd'])
        self.assertEqual({r['presence_basis'] for r in rows}, {'eligible_polygon'})
        self.assertEqual(s['a']['verification_status'], 'mixed')       # traffic_light 1 verified + 1 unverified
        self.assertEqual(s['b']['verification_status'], 'verified')
        self.assertEqual(s['c']['verification_status'], 'unverified')
        self.assertEqual(s['d']['verification_status'], 'unknown')

    def test_status_only_over_matched_classes(self):
        rows, _ = self.sel(['rider'], 'eligible')
        self.assertEqual(by_stem(rows)['a']['verification_status'], 'verified')  # traffic_light not requested

    def test_manifest_has_verification_counts(self):
        self.sel(['rider'], 'eligible')
        h = header(self.tmp / 'sel' / 'selected_candidate_manifest.csv')
        for col in ['verification_status'] + [f'{t}_{k}' for t in TARGETS
                                              for k in ('polygons', 'verified', 'unverified', 'verified_unknown')]:
            self.assertIn(col, h)
        self.assertEqual(h, header(self.tmp / 'sel' / 'rider_candidates.csv'))
        rows, _ = self.sel(['rider'], 'eligible', name='sel2')
        c = by_stem(rows)['c']
        self.assertEqual((int(c['rider_polygons']), int(c['rider_unverified'])), (2, 2))

    def test_summary_reports_basis_and_verification(self):
        _, summary = self.sel(['rider'], 'eligible')
        on_disk = json.loads((self.tmp / 'sel' / 'selection_summary.json').read_text())
        self.assertEqual(on_disk, json.loads(json.dumps(summary)))
        self.assertEqual(summary['presence_basis'], 'eligible_polygon')
        self.assertEqual(summary['presence_column'], '{class}_present')
        self.assertEqual(summary['verification_status_counts'], {'unverified': 1, 'verified': 2})
        self.assertEqual(summary['per_class_selected'], {'rider': 3})
        self.assertEqual(summary['polygon_sums_selected']['rider'],
                         {'polygons': 4, 'verified': 2, 'unverified': 2, 'verified_unknown': 0})
        self.assertIn('verified_semantics', summary)

    def test_summary_cooccurrence_among_selected(self):
        _, summary = self.sel(['rider', 'traffic_light'], 'eligible')
        self.assertEqual(summary['cooccurrence_selected']['rider']['traffic_light'], 1)
        self.assertEqual(summary['matched_class_count_histogram'], {'1': 2, '2': 1})

    def test_inconsistent_presence_column_raises(self):
        bad = dict(self.rows[2]); bad['rider_present_verified_only'] = 1   # verified=0 but flagged present
        write_csv(self.profile / 'dataset_profile.csv', POLY_FIELDS, [self.rows[0], bad])
        with self.assertRaises(SelectionError):
            self.sel(['rider'], 'verified_only')

    def test_missing_count_columns_raises(self):
        fields = BASE + [f'{t}_present_verified_only' for t in TARGETS] + [f'{t}_present' for t in TARGETS]
        rows = [{k: r[k] for k in fields} for r in self.rows]
        write_csv(self.profile / 'dataset_profile.csv', fields, rows)
        with self.assertRaises(SelectionError):
            self.sel(['rider'], 'eligible')

    def test_selection_dedup_and_seed(self):
        rows, _ = self.sel(['traffic_light', 'rider'], 'verified_only', seed=7, match='any')
        self.assertEqual(len(rows), 2)
        rows2, _ = self.sel(['traffic_light', 'rider'], 'verified_only', name='sel2', seed=7, match='any')
        self.assertEqual([r['item_id'] for r in rows], [r['item_id'] for r in rows2])

    # --- extraction ---
    def test_dry_run_and_extract_resume(self):
        self.sel(['rider'], 'verified_only', seed=1)
        manifest = self.tmp / 'sel' / 'selected_candidate_manifest.csv'
        report = extraction_dry_run(self.cfg, manifest, self.tmp / 'extract')
        self.assertEqual((report['selected_unique_samples'], report['image_files'], report['annotation_files']), (2, 2, 2))
        self.assertEqual(report['selected_uncompressed_bytes'], 12)
        self.assertEqual((report['image_uncompressed_bytes'], report['annotation_uncompressed_bytes']), (8, 4))
        self.assertTrue(report['sufficient'])
        self.assertEqual(report['presence_basis'], ['verified_polygon'])
        self.assertEqual(report['verification_status_counts'], {'verified': 2})
        self.assertEqual((report['collisions'], report['resumable_existing']), ([], 0))
        done = extract_selected(self.cfg, manifest, self.tmp / 'extract', execute=True)
        self.assertEqual(done['extracted_files'], 4)
        again = extract_selected(self.cfg, manifest, self.tmp / 'extract', execute=True)
        self.assertEqual(again['resumed_skips'], 4)
        self.assertEqual((again['collisions'], again['resumable_existing']), ([], 4))

    def test_dry_run_detects_existing_size_mismatch(self):
        self.sel(['rider'], 'verified_only')
        manifest = self.tmp / 'sel' / 'selected_candidate_manifest.csv'
        target = self.tmp / 'extract' / 'extracted' / 'images' / 'IMG/train/a_left.png'
        target.parent.mkdir(parents=True); target.write_bytes(b'xx')
        report = extraction_dry_run(self.cfg, manifest, self.tmp / 'extract')
        self.assertEqual([c['code'] for c in report['collisions']], ['existing_size_mismatch'])
        self.assertEqual(target.read_bytes(), b'xx')

    def _manual_manifest(self, rows):
        path = self.tmp / 'manual.csv'
        write_csv(path, MANIFEST_FIELDS, [{'selection_id': f's:{i}', 'source_id': 's', 'split': 'train',
                                           'item_id': f'train/{i}', 'stem': str(i), **r}
                                          for i, r in enumerate(rows)])
        return path

    def test_dry_run_detects_kind_conflict_and_execute_refuses(self):
        m = self._manual_manifest([{'image_member': 'IMG/train/a_left.png',
                                    'annotation_member': 'IMG/train/a_left.png'}])
        report = extraction_dry_run(self.cfg, m, self.tmp / 'extract')
        self.assertIn('kind_conflict', [c['code'] for c in report['collisions']])
        with self.assertRaises(SelectionError):
            extract_selected(self.cfg, m, self.tmp / 'extract', execute=True)
        self.assertFalse((self.tmp / 'extract' / 'extracted').exists())

    def test_dry_run_detects_case_conflict(self):
        m = self._manual_manifest([
            {'image_member': 'IMG/train/a_left.png', 'annotation_member': 'ANN/train/a_ann.json'},
            {'image_member': 'IMG/train/A_left.png', 'annotation_member': 'ANN/train/b_ann.json'}])
        report = extraction_dry_run(self.cfg, m, self.tmp / 'extract')
        self.assertIn('case_conflict', [c['code'] for c in report['collisions']])
        with self.assertRaises(SelectionError):
            extract_selected(self.cfg, m, self.tmp / 'extract', execute=True)

    def test_member_resolution_prefix_and_ambiguity(self):
        from types import SimpleNamespace
        from profiler.selection import _resolve_members
        arc = self.tmp / 'p.tar.gz'
        with tarfile.open(arc, 'w:gz') as tf:
            for name in ('root/IMG/train/a_left.png', 'x/b.png', 'b.png'):
                ti = tarfile.TarInfo(name); ti.size = 1; tf.addfile(ti, io.BytesIO(b'1'))
        cfg = SimpleNamespace(archive=arc)
        names, sizes, missing, unsafe = _resolve_members(cfg, {'IMG/train/a_left.png', 'zz.png'})
        self.assertEqual((names, missing, unsafe), ({'IMG/train/a_left.png': 'root/IMG/train/a_left.png'}, ['zz.png'], []))
        with self.assertRaises(SelectionError):      # two archive members end with /b.png or equal b.png
            _resolve_members(cfg, {'b.png'})
        with self.assertRaises(SelectionError):      # one member matches two manifest keys
            _resolve_members(cfg, {'x/b.png', 'b.png'})

    # --- CLI ---
    def test_cli_polygon_requires_presence_basis(self):
        base = ['select', '--config', str(self.cfg), '--profile-dir', str(self.profile), '--classes', 'rider']
        self.assertEqual(main(base + ['--out', str(self.tmp / 'c1')]), 2)
        self.assertFalse((self.tmp / 'c1' / 'selected_candidate_manifest.csv').exists())
        self.assertEqual(main(base + ['--out', str(self.tmp / 'c2'), '--presence-basis', 'eligible']), 0)
        self.assertTrue((self.tmp / 'c2' / 'selected_candidate_manifest.csv').exists())


class RasterSelectionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.cfg = self.tmp / 'r.yaml'; self.cfg.write_text(RASTER_CFG)
        self.profile = self.tmp / 'profile'; self.profile.mkdir()
        fields = ['item_id', 'split', 'stem', 'image_path', 'mask_path'] + \
                 [f'{t}_{k}' for t in TARGETS for k in ('pixels', 'present')]
        rows = []
        for stem, hits in (('x', {'traffic_light': 10}), ('y', {'rider': 5}), ('z', {})):
            r = {'item_id': f'train/{stem}', 'split': 'train', 'stem': stem,
                 'image_path': f'images/train/{stem}.jpg', 'mask_path': f'labels/train/{stem}_train_id.png'}
            for t in TARGETS:
                r[f'{t}_pixels'] = hits.get(t, 0); r[f'{t}_present'] = int(t in hits)
            rows.append(r)
        write_csv(self.profile / 'dataset_profile.csv', fields, rows)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_raster_behavior_unchanged(self):
        rows, summary = select_candidates(self.cfg, self.profile, self.tmp / 'sel', ['traffic_light', 'rider'])
        self.assertEqual([r['stem'] for r in rows], ['x', 'y'])
        self.assertEqual({r['presence_basis'] for r in rows}, {'raster_pixel'})
        self.assertEqual(header(self.tmp / 'sel' / 'selected_candidate_manifest.csv'), MANIFEST_FIELDS)
        self.assertEqual(summary['presence_basis'], 'raster_pixel')
        self.assertNotIn('verification_status_counts', summary)

    def test_raster_rejects_polygon_presence_basis(self):
        with self.assertRaises(SelectionError):
            select_candidates(self.cfg, self.profile, self.tmp / 'sel', ['rider'], presence_basis='eligible')

    def test_cli_raster_rejects_presence_basis(self):
        base = ['select', '--config', str(self.cfg), '--profile-dir', str(self.profile), '--classes', 'rider']
        self.assertEqual(main(base + ['--out', str(self.tmp / 'c1'), '--presence-basis', 'eligible']), 2)
        self.assertEqual(main(base + ['--out', str(self.tmp / 'c2')]), 0)


if __name__ == '__main__':
    unittest.main()
