"""Tests for batch extraction + native masks + harmonization + validation (MINING-005)."""
import csv
import hashlib
import io
import json
import shutil
import tarfile
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from profiler.batch import BatchError, run_batch, validate_batch
from profiler.cli import main

V2 = Path(__file__).parents[1] / 'configs/mappings/idd_to_bdd100k19_v2.yaml'

CFG = '''source_id: s
format: cityscapes_polygon_json
archive: data.tar.gz
extracted_root: null
splits:
  train: {images: IMG/train, annotations: ANN/train}
pairing: {image_suffix: _left.png, annotation_suffix: _ann.json}
annotation: {object_path: objects, class_field: label, polygon_field: polygon}
target_mapping:
  traffic_light: {source_label: traffic light}
  rider: {source_label: rider}
  motorcycle: {source_label: motorcycle}
  bicycle: {source_label: bicycle}
policy: {profile_splits: [train], val_test_requires_approval: true}
'''

MAN_FIELDS = ['selection_id', 'source_id', 'split', 'item_id', 'stem', 'image_member',
              'annotation_member', 'matched_classes', 'verification_status']


def box(label, x0, y0, x1, y1):
    return {'label': label, 'polygon': [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]}


def png(w, h):
    b = io.BytesIO(); Image.new('RGB', (w, h), (100, 150, 200)).save(b, 'PNG'); return b.getvalue()


def ann(w, h, objects):
    return json.dumps({'imgWidth': w, 'imgHeight': h, 'objects': objects}).encode()


# The production resize target is fixed at 1280x720 (validate_mapping guard, D-028), so the
# fixtures are 2x that size and the unmodified v2 mapping is used.
ROAD = box('road', 0, 960, 2559, 1439)
TINY_TL = box('traffic light', 100, 100, 100, 103)   # 1x4 column at even x; NEAREST at scale 0.5 samples odd x -> lost
BIG_TL = box('traffic light', 20, 20, 59, 59)        # 1600 px native -> 20x20 = 400 px output
SAMPLES = {
    # stem: (image size, annotation size, objects, matched_classes)
    'a': ((2560, 1440), (2560, 1440), [ROAD, BIG_TL, TINY_TL], 'traffic_light'),
    'b': ((2560, 1600), (2560, 1600), [box('rider', 100, 50, 199, 149)], 'rider'),  # scale 0.45, 64 px side pads
    'c': ((2400, 1440), (2560, 1440), [ROAD], 'rider'),                     # size mismatch -> invalid
    'd': ((2560, 1440), (2560, 1440), [ROAD, TINY_TL], 'traffic_light'),     # intended class lost -> warning
}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rows(path):
    with open(path, newline='') as f:
        return {r['sample_id']: r for r in csv.DictReader(f)}


class BatchTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.members = {}
        for stem, (isz, asz, objs, _) in SAMPLES.items():
            self.members[f'IMG/train/{stem}_left.png'] = png(*isz)
            self.members[f'ANN/train/{stem}_ann.json'] = ann(*asz, objs)
        with tarfile.open(self.tmp / 'data.tar.gz', 'w:gz') as tf:
            for name, data in self.members.items():
                ti = tarfile.TarInfo(name); ti.size = len(data); tf.addfile(ti, io.BytesIO(data))
        self.cfg = self.tmp / 'cfg.yaml'; self.cfg.write_text(CFG)
        self.mapping = self.tmp / 'mapping.yaml'; self.mapping.write_bytes(V2.read_bytes())  # unmodified production v2
        self.manifest = self.tmp / 'selected_candidate_manifest.csv'
        with open(self.manifest, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=MAN_FIELDS); w.writeheader()
            for i, (stem, (_, _, _, cls)) in enumerate(SAMPLES.items(), 1):
                w.writerow({'selection_id': f's:{i:06d}', 'source_id': 's', 'split': 'train',
                            'item_id': f'train/{stem}', 'stem': stem,
                            'image_member': f'IMG/train/{stem}_left.png',
                            'annotation_member': f'ANN/train/{stem}_ann.json',
                            'matched_classes': cls, 'verification_status': 'unverified'})
        self.out = self.tmp / 'batches'
        self.bdir = self.out / 'B_T'

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_exec(self, **kw):
        return run_batch(self.cfg, self.manifest, self.mapping, 'B_T', self.out, execute=True, **kw)

    def test_dry_run_writes_nothing(self):
        rep = run_batch(self.cfg, self.manifest, self.mapping, 'B_T', self.out)
        self.assertTrue(rep['dry_run'])
        self.assertEqual(rep['planned_samples'], 4)
        self.assertEqual(rep['missing_members'], [])
        self.assertFalse(self.out.exists())

    def test_execute_counts_and_layout(self):
        s = self.run_exec()
        self.assertEqual(s['counts'], {'manifest_rows': 4, 'extracted_pairs': 4, 'native_masks': 3,
                                       'harmonized_pairs': 3, 'valid': 2, 'warning': 1, 'invalid': 1})
        self.assertIs(s['qc_approved'], False)
        self.assertIs(s['training_ready'], False)
        for rel in ('source/images', 'source/annotations', 'native/masks', 'dataset/images', 'dataset/masks',
                    'previews', 'manifest.csv', 'batch_config.yaml', 'class_mapping.yaml',
                    'validation_report.csv', 'batch_summary.json'):
            self.assertTrue((self.bdir / rel).exists(), rel)
        self.assertEqual((self.bdir / 'class_mapping.yaml').read_bytes(), self.mapping.read_bytes())
        man = rows(self.bdir / 'manifest.csv')
        self.assertEqual(set(man), {'a', 'b', 'd'})            # invalid c excluded from manifest
        rep = rows(self.bdir / 'validation_report.csv')
        self.assertEqual(rep['c']['validation_status'], 'invalid')
        self.assertIn('size', rep['c']['errors'])               # failure evidence preserved
        self.assertEqual(rep['d']['validation_status'], 'warning')
        self.assertEqual(rep['d']['intended_classes_lost'], 'traffic_light')
        self.assertEqual(rep['a']['verification_status'], 'unverified')
        self.assertTrue(rep['a']['mapping_version'].endswith('@v2'))

    def test_source_bytes_preserved_and_hashed(self):
        self.run_exec()
        src = self.bdir / 'source/images/a_left.png'
        self.assertEqual(src.read_bytes(), self.members['IMG/train/a_left.png'])
        self.assertEqual((self.bdir / 'source/annotations/a_ann.json').read_bytes(),
                         self.members['ANN/train/a_ann.json'])
        man = rows(self.bdir / 'manifest.csv')
        self.assertEqual(man['a']['source_image_sha256'], sha(src))
        self.assertEqual(man['a']['mask_sha256'], sha(self.bdir / man['a']['mask_path']))

    def test_masks_values_dimensions_and_padding(self):
        self.run_exec()
        native = Image.open(self.bdir / 'native/masks/a.png')
        self.assertEqual((native.mode, native.size), ('L', (2560, 1440)))   # native = source resolution
        for stem in ('a', 'b', 'd'):
            img = Image.open(self.bdir / f'dataset/images/{stem}.png')
            m = Image.open(self.bdir / f'dataset/masks/{stem}.png')
            self.assertEqual((img.mode, img.size, m.mode, m.size), ('RGB', (1280, 720), 'L', (1280, 720)))
            self.assertTrue(set(np.unique(np.asarray(m)).tolist()) <= set(range(19)) | {255})
        mb = np.asarray(Image.open(self.bdir / 'dataset/masks/b.png'))
        self.assertTrue((mb[:, :64] == 255).all() and (mb[:, -64:] == 255).all())
        self.assertEqual(int((mb == 12).sum()) > 0, True)
        rep = rows(self.bdir / 'validation_report.csv')
        self.assertAlmostEqual(float(rep['b']['padding_ratio']), 0.1)
        self.assertAlmostEqual(float(rep['a']['scale']), 0.5)

    def test_target_pixel_counts_and_object_survival(self):
        self.run_exec()
        a = rows(self.bdir / 'validation_report.csv')['a']
        self.assertEqual(int(a['traffic_light_px_native']), 1604)
        self.assertEqual(int(a['traffic_light_px_output']), 400)
        self.assertEqual(int(a['traffic_light_objects_survived']), 1)
        self.assertEqual(int(a['traffic_light_objects_lost']), 1)
        self.assertEqual(a['targets_lost_after_resize'], '')
        self.assertEqual(a['validation_status'], 'valid')
        s = json.loads((self.bdir / 'batch_summary.json').read_text())
        self.assertEqual(s['object_survival']['traffic_light']['lost'], 2)   # a + d tiny lights
        for key in ('min', 'p50', 'max'):
            self.assertIn(key, s['distributions']['padding_ratio'])

    def test_rerun_is_idempotent(self):
        self.run_exec()
        before = {p: sha(p) for p in self.bdir.rglob('*.png')}
        s = self.run_exec()
        self.assertEqual(s['counts']['valid'], 2)
        self.assertEqual({p: sha(p) for p in self.bdir.rglob('*.png')}, before)

    def test_conflicting_existing_source_file_raises(self):
        p = self.bdir / 'source/images/a_left.png'
        p.parent.mkdir(parents=True); p.write_bytes(b'not the source')
        with self.assertRaises(BatchError):
            self.run_exec()

    def test_validate_batch_detects_corrupted_mask(self):
        self.run_exec()
        self.assertEqual(validate_batch(self.bdir)['invalid'], 0)
        p = self.bdir / 'dataset/masks/a.png'
        m = np.asarray(Image.open(p)).copy(); m[0, 0] = 99
        Image.fromarray(m).save(p)
        res = validate_batch(self.bdir)
        self.assertEqual(res['invalid'], 1)
        self.assertIn('a', res['invalid_samples'])

    def test_previews_are_separate_from_training_masks(self):
        self.run_exec()
        self.assertTrue((self.bdir / 'previews/samples/a.png').is_file())
        self.assertTrue((self.bdir / 'previews/contact_sheets/traffic_light.png').is_file())
        self.assertEqual(sorted(p.name for p in (self.bdir / 'dataset/masks').iterdir()), ['a.png', 'b.png', 'd.png'])

    def test_no_harmonize_writes_native_masks_only(self):
        s = self.run_exec(do_harmonize=False, previews=False)
        self.assertEqual(s['counts']['native_masks'], 3)
        self.assertEqual(s['counts']['harmonized_pairs'], 0)
        self.assertEqual(list((self.bdir / 'dataset/masks').glob('*.png')), [])

    def test_cli_dry_run_execute_and_validate(self):
        base = ['harmonize', '--config', str(self.cfg), '--manifest', str(self.manifest),
                '--mapping', str(self.mapping), '--batch-id', 'B_T', '--out', str(self.out)]
        self.assertEqual(main(base), 0)
        self.assertFalse(self.out.exists())
        self.assertEqual(main(base + ['--execute', '--no-previews']), 0)
        self.assertTrue((self.bdir / 'batch_summary.json').is_file())
        self.assertEqual(main(['validate-batch', '--batch-dir', str(self.bdir)]), 0)


class SmallObjectTileTest(unittest.TestCase):
    def test_small_object_tile_fits_contact_sheet_cell(self):
        # Regression: tiles were 384px wide with variable height and overlapped in the 320x180 grid.
        from profiler.batch import _small_object_tile
        src = Image.new('RGB', (200, 900), (10, 20, 30))
        native = np.full((900, 200), 255, np.uint8)
        native[100:800, 90:110] = 6
        tile = _small_object_tile(src, native, 6)
        self.assertEqual(tile.size, (320, 180))
        self.assertIsNone(_small_object_tile(src, native, 12))


if __name__ == '__main__':
    unittest.main()
