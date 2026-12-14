"""Synthetic tar.gz fixture tests for polygon_annotation mode. Run: python -m unittest tests.test_polygon -v"""
import csv
import io
import json
import shutil
import tarfile
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from PIL import Image

from profiler.cli import main
from profiler.polygon_config import load_polygon_config
from profiler.polygon_preview import make_polygon_previews
from profiler.polygon_scan import check_polygon, run_polygon_profile, write_candidates

CFG = '''source_id: synth_poly
output_id: synth
format: cityscapes_polygon_json
archive: data.tar.gz
splits:
  train: {images: IDD/leftImg8bit/train, annotations: IDD/gtFine/train}
  val: {images: IDD/leftImg8bit/val, annotations: IDD/gtFine/val}
pairing: {image_suffix: _leftImg8bit.png, annotation_suffix: _gtFine_polygons.json}
annotation: {object_path: objects, class_field: label, polygon_field: polygon, deleted_field: deleted,
             exclude_if_deleted: true, verified_field: verified, draw_field: draw, exclude_if_not_drawable: true}
target_mapping:
  traffic_light: {source_label: traffic light}
  rider: {source_label: rider}
  motorcycle: {source_label: motorcycle}
  bicycle: {source_label: bicycle}
policy: {profile_splits: [train], val_test_requires_approval: true}
'''
SQ = [[1, 1], [5, 1], [5, 4], [1, 4]]


def obj(label, poly=SQ, **kw):
    return {'label': label, 'polygon': poly, **kw}


class PolygonTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        members = []

        def ann(split, stem, objects, raw=None):
            doc = {'imgWidth': 20, 'imgHeight': 10, 'objects': objects}
            members.append((f'IDD/gtFine/{split}/{stem}_gtFine_polygons.json',
                            raw if raw is not None else json.dumps(doc).encode()))

        def img(split, stem):
            b = io.BytesIO()
            Image.new('RGB', (20, 10), (40, 40, 40)).save(b, 'PNG')
            members.append((f'IDD/leftImg8bit/{split}/{stem}_leftImg8bit.png', b.getvalue()))

        ann('train', 'c1/a', [obj('traffic light', verified=1), obj('rider', verified=0),
                              obj('motorcycle', deleted=1), obj('bicycle', draw=False),
                              obj('traffic light', [[1, 1], [2, 2]]), obj('car')])
        img('train', 'c1/a')
        ann('train', 'c1/b', [obj('bicycle'), obj('rider', [[1, 1], [30, 1], [30, 4]], verified=1)])
        img('train', 'c1/b')
        ann('train', 'c1/c', [obj('car')]); img('train', 'c1/c')
        ann('train', 'c1/d', [obj('rider')])                 # no image
        img('train', 'c1/e')                                  # no annotation
        ann('train', 'c1/f', [], raw=b'{not json'); img('train', 'c1/f')
        ann('val', 'c2/v1', [obj('traffic light')]); img('val', 'c2/v1')
        with tarfile.open(self.tmp / 'data.tar.gz', 'w:gz') as tf:
            for name, data in members:
                ti = tarfile.TarInfo(name); ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
        self.cfg_path = self.tmp / 'synth.yaml'
        self.cfg_path.write_text(CFG)
        self.cfg = load_polygon_config(self.cfg_path)
        self.out = self.tmp / 'out'

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def run_quiet(self, **kw):
        with redirect_stdout(io.StringIO()):
            return run_polygon_profile(self.cfg, ['train'], self.out, **kw)

    def test_full_scan_statistics(self):
        s = self.run_quiet()
        self.assertEqual((s['profiling_mode'], s['presence_basis'], s['pixel_metrics']),
                         ('polygon_annotation', 'eligible_polygon', None))
        sp = s['splits']['train']
        self.assertEqual((sp['annotations'], sp['images'], sp['stem_paired']), (5, 5, 4))
        self.assertEqual((sp['valid_pairs_profiled'], sp['missing_image'], sp['missing_annotation'],
                          sp['invalid_pairs_fatal'], sp['pending']), (3, 1, 1, 1, 0))
        o = s['overall']
        self.assertEqual(o['images_with_class'], {'traffic_light': 1, 'rider': 2, 'motorcycle': 0, 'bicycle': 1})
        self.assertEqual(o['images_with_class_verified_only']['rider'], 1)
        self.assertEqual(o['images_with_any_target'], 2)
        self.assertEqual(o['cooccurrence']['traffic_light']['rider'], 1)
        pc = o['polygon_counts']
        self.assertEqual((pc['traffic_light']['polygons'], pc['traffic_light']['verified'], pc['traffic_light']['invalid']), (1, 1, 1))
        self.assertEqual((pc['rider']['polygons'], pc['rider']['verified'], pc['rider']['unverified']), (2, 1, 1))
        self.assertEqual(pc['motorcycle']['deleted'], 1)
        self.assertEqual((pc['bicycle']['not_drawable'], pc['bicycle']['verified_unknown']), (1, 1))
        self.assertTrue(s['complete'])
        rows = {r['stem']: r for r in csv.DictReader(open(self.out / 'dataset_profile.csv'))}
        self.assertEqual(rows['c1/a']['traffic_light_geom_area_pre_overlap'], '12.00')
        self.assertEqual(rows['c1/a']['profiling_mode'], 'polygon_annotation')
        self.assertNotIn('traffic_light_pixels', rows['c1/a'])
        codes = sorted(e['code'] for e in csv.DictReader(open(self.out / 'processing_errors.csv')))
        self.assertEqual(codes, sorted(['annotation_unreadable', 'missing_annotation', 'missing_image',
                                        'polygon_out_of_bounds', 'polygon_too_few_points']))

    def test_resume_idempotence_and_partial_line(self):
        s1 = self.run_quiet(limit=2)
        self.assertFalse(s1['complete'])
        self.assertEqual(s1['splits']['train']['pending'], 3)
        with open(self.out / '_work' / 'rows.jsonl', 'a') as f:
            f.write('{"item_id": "train/c1/')
        self.assertTrue(self.run_quiet()['complete'])
        first = [(self.out / n).read_text() for n in ('dataset_profile.csv', 'processing_errors.csv', 'dataset_summary.json')]
        self.run_quiet()
        again = [(self.out / n).read_text() for n in ('dataset_profile.csv', 'processing_errors.csv', 'dataset_summary.json')]
        self.assertEqual(first, again)

    def test_check_polygon_cases(self):
        self.assertEqual(check_polygon([[0, 0], [1, 1], [2, 2]], 10, 10)[0], 'polygon_zero_area')
        self.assertEqual(check_polygon([[0, 0], [0, 0], [1, 1], [1, 1]], 10, 10)[0], 'polygon_degenerate')
        self.assertEqual(check_polygon([[0, 0], [1, 0], [float('nan'), 1]], 10, 10)[0], 'polygon_non_finite')
        self.assertEqual(check_polygon([[0, 0], [True, 0], [1, 1]], 10, 10)[0], 'polygon_non_numeric')
        self.assertEqual(check_polygon('x', 10, 10)[0], 'polygon_not_list')
        self.assertEqual(check_polygon(SQ, 10, 10), (None, 12.0, None))

    def test_candidates(self):
        self.run_quiet()
        c = self.tmp / 'cand.csv'
        self.assertEqual(write_candidates(self.cfg, self.out, c, classes=['rider']), 2)
        self.assertEqual(write_candidates(self.cfg, self.out, c, classes=['traffic_light', 'rider'], match='all'), 1)
        self.assertEqual(write_candidates(self.cfg, self.out, c, classes=['rider'], verified_only=True), 1)
        r = next(csv.DictReader(open(c)))
        self.assertEqual((r['stem'], r['qc_approved'], r['review_status'], r['presence_basis']),
                         ('c1/b', 'false', 'unreviewed', 'eligible_polygon'))

    def test_preview_recount_matches(self):
        self.run_quiet()
        with redirect_stdout(io.StringIO()):
            man = make_polygon_previews(self.cfg, self.out, max_width=64)
        self.assertEqual(len(man), 4)
        self.assertTrue(all(m['match'] for m in man))
        self.assertTrue((self.out / 'previews' / 'rider__sheet.png').exists())

    def test_cli(self):
        base = ['--config', str(self.cfg_path)]
        prof = ['profile'] + base + ['--out', str(self.out)]
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(main(prof + ['--splits', 'val']), 2)
            self.assertEqual(main(prof + ['--dry-run']), 0)
            self.assertFalse(self.out.exists())
            self.assertEqual(main(prof), 0)
            self.assertEqual(main(['summary'] + base + ['--profile-dir', str(self.out)]), 0)
            self.assertEqual(main(['candidates'] + base + ['--profile-dir', str(self.out),
                                                           '--out', str(self.tmp / 'c.csv')]), 0)
            self.assertEqual(main(['preview'] + base + ['--profile-dir', str(self.out), '--max-width', '64']), 0)
        self.assertEqual(len(list(csv.DictReader(open(self.tmp / 'c.csv')))), 2)


if __name__ == '__main__':
    unittest.main()
