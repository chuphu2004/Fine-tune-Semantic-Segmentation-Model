"""Synthetic-fixture tests. Run: python -m unittest tests.test_profiler -v"""
import io
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
from PIL import Image

from profiler.cli import main
from profiler.config import ConfigError, load_config
from profiler.preview import make_previews
from profiler.scan import ResumeError, read_csv, run_profile

CFG = '''source_id: synth
format: indexed_png
extracted_root: data
splits:
  train: {images: images/train, masks: labels/train}
  val: {images: images/val, masks: labels/val}
pairing: {image_suffix: .jpg, mask_suffix: _train_id.png}
mask: {mode: L, width: 8, height: 4, ignore_value: 255, allowed_values: [0, 6, 12, 17, 18, 255]}
target_mapping: {traffic_light: 6, rider: 12, motorcycle: 17, bicycle: 18}
policy: {profile_splits: [train], val_test_requires_approval: true}
'''


class ProfilerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        d = self.tmp / 'data'
        for s in ('train', 'val'):
            (d / 'images' / s).mkdir(parents=True)
            (d / 'labels' / s).mkdir(parents=True)

        def img(split, stem, size=(8, 4)):
            Image.new('RGB', size, (10, 10, 10)).save(d / 'images' / split / f'{stem}.jpg')

        def mask(split, stem, arr):
            Image.fromarray(np.asarray(arr, dtype=np.uint8)).save(d / 'labels' / split / f'{stem}_train_id.png')

        a = np.zeros((4, 8)); a[0, 0:2] = 6; a[1, 0:3] = 12; a[3, 7] = 255
        b = np.zeros((4, 8)); b[2, 0:4] = 17; b[3, 0] = 18; b[3, 1] = 9
        img('train', 'a'); mask('train', 'a', a)
        img('train', 'b'); mask('train', 'b', b)
        img('train', 'c'); mask('train', 'c', np.zeros((4, 8)))
        img('train', 'd', size=(10, 4)); mask('train', 'd', np.zeros((4, 8)))
        img('train', 'e'); (d / 'labels' / 'train' / 'e_train_id.png').write_bytes(b'not a png')
        img('train', 'f')
        mask('train', 'g', np.zeros((4, 8)))
        v = np.zeros((4, 8)); v[0, 0] = 6
        img('val', 'v1'); mask('val', 'v1', v)
        self.cfg_path = self.tmp / 'synth.yaml'
        self.cfg_path.write_text(CFG)
        self.cfg = load_config(self.cfg_path)
        self.out = self.tmp / 'out'

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def run_quiet(self, cfg=None, **kw):
        with redirect_stdout(io.StringIO()):
            return run_profile(cfg or self.cfg, ['train'], self.out, **kw)

    def test_full_scan_statistics(self):
        s = self.run_quiet()
        o = s['overall']
        self.assertEqual((o['images'], o['annotations'], o['stem_paired']), (6, 6, 5))
        self.assertEqual((o['valid_pairs_profiled'], o['invalid_pairs_fatal']), (3, 2))
        self.assertEqual((o['missing_mask'], o['missing_image'], o['pending']), (1, 1, 0))
        self.assertEqual(o['images_with_class'], {'traffic_light': 1, 'rider': 1, 'motorcycle': 1, 'bicycle': 1})
        self.assertEqual(o['images_with_any_target'], 2)
        self.assertEqual(o['cooccurrence']['traffic_light']['rider'], 1)
        self.assertEqual(o['cooccurrence']['motorcycle']['traffic_light'], 0)
        self.assertEqual(o['items_with_warnings'], 1)
        self.assertTrue(s['complete'])
        rows = {r['stem']: r for r in read_csv(self.out / 'dataset_profile.csv')}
        self.assertEqual(rows['a']['traffic_light_pixels'], '2')
        self.assertEqual(rows['a']['rider_pixels'], '3')
        self.assertEqual((rows['a']['ignore_pixels'], rows['a']['valid_pixels']), ('1', '31'))
        self.assertEqual(rows['a']['traffic_light_ratio'], f'{2 / 32:.8f}')
        self.assertEqual(rows['b']['unexpected_values'], '9')
        codes = sorted(e['code'] for e in read_csv(self.out / 'processing_errors.csv'))
        self.assertEqual(codes, sorted(['missing_image', 'missing_mask', 'size_mismatch',
                                        'unreadable_mask', 'unexpected_values']))

    def test_resume_and_idempotence(self):
        s1 = self.run_quiet(limit=2)
        self.assertFalse(s1['complete'])
        self.assertEqual(s1['overall']['pending'], 3)
        self.assertTrue(self.run_quiet()['complete'])
        first = (self.out / 'dataset_profile.csv').read_text()
        first_err = (self.out / 'processing_errors.csv').read_text()
        self.run_quiet()
        self.assertEqual((self.out / 'dataset_profile.csv').read_text(), first)
        self.assertEqual((self.out / 'processing_errors.csv').read_text(), first_err)
        self.assertEqual(len(read_csv(self.out / '_work' / 'rows.csv')), 3)

    def test_partial_line_repaired(self):
        self.run_quiet(limit=1)
        with open(self.out / '_work' / 'rows.csv', 'a') as f:
            f.write('train/b,train,b,partial')
        s = self.run_quiet()
        self.assertTrue(s['complete'])
        self.assertEqual(s['overall']['valid_pairs_profiled'], 3)

    def test_config_change_blocks_resume(self):
        self.run_quiet(limit=1)
        self.cfg_path.write_text(CFG + '# changed\n')
        with self.assertRaises(ResumeError):
            self.run_quiet(cfg=load_config(self.cfg_path))

    def test_polygon_format_blocked(self):
        p = self.tmp / 'poly.yaml'
        p.write_text(CFG.replace('indexed_png', 'cityscapes_polygon_json'))
        with self.assertRaises(ConfigError):
            load_config(p)

    def test_cli_eval_gate_and_dry_run(self):
        base = ['profile', '--config', str(self.cfg_path), '--out', str(self.out)]
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(main(base + ['--splits', 'val']), 2)
            self.assertFalse(self.out.exists())
            self.assertEqual(main(base + ['--dry-run']), 0)
            self.assertFalse(self.out.exists())
            self.assertEqual(main(base + ['--splits', 'val', '--allow-eval-splits']), 0)

    def test_preview_recount_matches(self):
        self.run_quiet()
        with redirect_stdout(io.StringIO()):
            man = make_previews(self.cfg, self.out, max_width=64)
        self.assertEqual(len(man), 4)
        self.assertTrue(all(m['match'] for m in man))
        self.assertTrue((self.out / 'previews' / 'traffic_light__sheet.png').exists())


if __name__ == '__main__':
    unittest.main()
