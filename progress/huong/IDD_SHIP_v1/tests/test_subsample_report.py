import csv
import json
import tempfile
import unittest
from pathlib import Path

from profiler.cli import main
from profiler.report import BDD19, ReportError, build_batch_report, build_selection_report
from profiler.selection import SelectionError
from profiler.subsample import parse_quotas, quota_subsample

FIELDS = ['selection_id', 'split', 'item_id', 'matched_classes', 'review_status', 'qc_approved']


def _manifest(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def _pool_rows():
    rows = []
    for i in range(40):
        cls = ['rider', 'motorcycle']
        if i % 10 == 0:
            cls.append('traffic_light')
        if i % 8 == 0:
            cls.append('bicycle')
        rows.append({'selection_id': f's:{i:03d}', 'split': 'train', 'item_id': f'train/x/{i:03d}',
                     'matched_classes': ';'.join(cls), 'review_status': 'unreviewed', 'qc_approved': 'false'})
    return rows


class SubsampleTest(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.pool = self.d / 'pool.csv'
        _manifest(self.pool, _pool_rows())
        self.excl = self.d / 'excl.csv'
        _manifest(self.excl, _pool_rows()[:5])  # excludes 000 (tl+bicycle) .. 004

    def test_quota_and_exclusion(self):
        rows, note = quota_subsample(self.pool, self.d / 'o', 10, 7, {'traffic_light': 3, 'bicycle': 4},
                                     [self.excl])
        ids = [r['item_id'] for r in rows]
        self.assertEqual(len(ids), 10)
        self.assertEqual(ids, sorted(ids))
        self.assertFalse({f'train/x/{i:03d}' for i in range(5)} & set(ids))
        self.assertEqual(note['class_counts_pool_available']['traffic_light'], 3)
        self.assertEqual(note['class_counts_pool_available']['bicycle'], 4)
        self.assertEqual(note['class_counts_selected']['traffic_light'], 3)
        self.assertEqual(note['class_counts_selected']['bicycle'], 4)
        self.assertEqual(note['excluded_rows'], 5)
        self.assertTrue((self.d / 'o' / 'subsample_note.json').is_file())

    def test_deterministic(self):
        a, _ = quota_subsample(self.pool, self.d / 'a', 12, 3, {'bicycle': 2})
        b, _ = quota_subsample(self.pool, self.d / 'b', 12, 3, {'bicycle': 2})
        self.assertEqual([r['item_id'] for r in a], [r['item_id'] for r in b])
        self.assertEqual((self.d / 'a' / 'selected_candidate_manifest.csv').read_bytes(),
                         (self.d / 'b' / 'selected_candidate_manifest.csv').read_bytes())

    def test_errors(self):
        with self.assertRaises(SelectionError):
            quota_subsample(self.pool, self.d / 'e1', 10, 1, {'traffic_light': 9})  # pool has 4
        with self.assertRaises(SelectionError):
            quota_subsample(self.pool, self.d / 'e2', 3, 1, {'traffic_light': 4, 'bicycle': 5})
        with self.assertRaises(SelectionError):
            quota_subsample(self.pool, self.d / 'e3', 41, 1)
        (self.d / 'full').mkdir()
        (self.d / 'full' / 'x').write_text('x')
        with self.assertRaises(SelectionError):
            quota_subsample(self.pool, self.d / 'full', 5, 1)
        for bad in (['car=1'], ['bicycle'], ['bicycle=-1'], ['bicycle=1', 'bicycle=2'], ['bicycle=a']):
            with self.assertRaises(SelectionError):
                parse_quotas(bad)

    def test_cli(self):
        self.assertEqual(main(['subsample', '--pool', str(self.pool), '--n', '5', '--seed', '1',
                               '--min-per-class', 'bicycle=2', '--out', str(self.d / 'c')]), 0)
        self.assertEqual(main(['subsample', '--pool', str(self.pool), '--n', '5', '--seed', '1',
                               '--min-per-class', 'car=2', '--out', str(self.d / 'c2')]), 2)


def _vr_row(sid, status, matched, out_px, nat_px, ow=8, oh=5, nw=8, nh=4, natw=10, nath=5):
    area, nat = ow * oh, natw * nath
    r = {'sample_id': sid, 'item_id': sid, 'validation_status': status, 'matched_classes': matched,
         'output_width': ow, 'output_height': oh, 'new_width': nw, 'new_height': nh,
         'native_width': natw, 'native_height': nath, 'padding_ratio': f'{(area - nw * nh) / area:.8f}',
         'final_ignore_pixel_ratio': f'{(area - sum(out_px.values())) / area:.8f}',
         'native_ignore_ratio': f'{(nat - sum(nat_px.values())) / nat:.8f}'}
    for c in BDD19:
        r[f'{c}_px_native'] = nat_px.get(c, 0)
        r[f'{c}_px_output'] = out_px.get(c, 0)
    return r


class ReportTest(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.bd = self.d / 'batches' / 'TB'
        self.bd.mkdir(parents=True)
        rows = [
            _vr_row('a', 'valid', 'traffic_light;rider', {'road': 10, 'traffic_light': 10, 'rider': 6},
                    {'road': 15, 'traffic_light': 12, 'rider': 8}),
            _vr_row('b', 'warning', 'bicycle', {'road': 20, 'bicycle': 4}, {'road': 30, 'bicycle': 5}),
            _vr_row('c', 'invalid', 'rider', {'road': 32}, {'road': 50}),
        ]
        fields = list(rows[0])
        with open(self.bd / 'validation_report.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        (self.bd / 'batch_summary.json').write_text(json.dumps(
            {'batch_id': 'TB', 'counts': {'valid': 1, 'warning': 1, 'invalid': 1}}))

    def _read(self, p):
        with open(p, newline='') as f:
            return list(csv.DictReader(f))

    def test_batch(self):
        s = build_batch_report(self.bd, self.d / 'r', charts=False)
        self.assertEqual(s['rows_included'], 2)
        self.assertEqual(s['mismatches'], [])
        self.assertEqual(s['native_mismatches_informational'], [])
        pt = s['pixel_totals']
        self.assertEqual(pt['padding_px'], 16)
        self.assertEqual(pt['labeled_output_px'], 50)
        self.assertEqual(pt['ignore_in_image_px'], 64 - 50)
        cls = {r['class']: r for r in self._read(self.d / 'r' / 'class_pixel_stats.csv')}
        self.assertEqual(cls['traffic_light']['train_id'], '6')
        self.assertEqual(cls['road']['output_px'], '30')  # invalid row excluded
        self.assertEqual(cls['bicycle']['share_of_labeled_output'], str(round(4 / 50, 6)))
        tg = {r['class']: r for r in self._read(self.d / 'r' / 'target_class_stats.csv')}
        self.assertEqual(tg['rider']['intended_samples'], '1')
        self.assertEqual(tg['motorcycle']['present_in_output'], '0')
        self.assertFalse(any((self.bd / n).exists() for n in ('REPORT.md', 'report_summary.json')))

    def test_mismatch_and_cli_exit(self):
        p = self.bd / 'validation_report.csv'
        rows = self._read(p)
        rows[0]['final_ignore_pixel_ratio'] = '0.10000000'
        with open(p, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        self.assertEqual(main(['report', '--batch-dir', str(self.bd), '--out', str(self.d / 'm'), '--no-charts']), 1)

    def test_overwrite_and_guard(self):
        out = self.d / 'r2'
        build_batch_report(self.bd, out, charts=False)
        (out / 'mine.txt').write_text('keep')
        with self.assertRaises(ReportError):
            build_batch_report(self.bd, out, charts=False)
        build_batch_report(self.bd, out, charts=False, overwrite=True)
        self.assertEqual((out / 'mine.txt').read_text(), 'keep')
        with self.assertRaises(ReportError):
            build_batch_report(self.bd, self.bd / 'report', charts=False)

    def test_selection(self):
        m1 = self.d / 's1' / 'selected_candidate_manifest.csv'
        _manifest(m1, _pool_rows())
        s = build_selection_report([f'pool={m1}'], self.d / 'sr', charts=False)
        self.assertEqual(s['selections']['pool']['rows'], 40)
        t = {r['class']: r for r in self._read(self.d / 'sr' / 'selection_class_table.csv')}
        self.assertEqual(t['traffic_light']['images'], '4')
        self.assertEqual(t['bicycle']['images'], '5')
        with self.assertRaises(ReportError):
            build_selection_report([f'a={m1}', f'a={m1}'], self.d / 'sr2', charts=False)


if __name__ == '__main__':
    unittest.main()
