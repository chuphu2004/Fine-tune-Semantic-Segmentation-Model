"""Focused synthetic checks for IDD polygon rasterization and harmonization."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from profiler.harmonize import (
    BDD19, MappingError, RasterError, harmonize, load_mapping, rasterize_native,
    to_bdd, validate_mapping,
)

MAPPING_PATH = Path(__file__).parents[1] / 'configs/mappings/idd_to_bdd100k19_v2.yaml'


def polygon(label, points, **flags):
    return {'label': label, 'polygon': points, **flags}


class HarmonizeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mapping = load_mapping(MAPPING_PATH)
        cls.raw_mapping = yaml.safe_load(MAPPING_PATH.read_text())

    def test_v2_mapping_validates_and_target_ids_are_valid(self):
        self.assertEqual(validate_mapping(self.raw_mapping), [])
        self.assertEqual(tuple(self.raw_mapping['target_classes']), BDD19)
        self.assertEqual({self.mapping.lut[self.mapping.name_to_id[x]] for x in
                          ('traffic light', 'rider', 'motorcycle', 'bicycle')}, {6, 12, 17, 18})
        for spec in self.raw_mapping['labels'].values():
            self.assertIn(spec['bdd_train_id'], set(range(19)) | {255})

    def test_mapping_validation_rejects_duplicate_native_ids(self):
        raw = json.loads(json.dumps(self.raw_mapping))
        raw['labels']['rider']['id'] = raw['labels']['traffic light']['id']
        self.assertTrue(any('duplicate id' in e for e in validate_mapping(raw)))
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / 'bad.yaml'
            bad.write_text(yaml.safe_dump(raw))
            with self.assertRaises(MappingError):
                load_mapping(bad)

    def test_mapping_validation_rejects_non_nearest_mask_resampling(self):
        raw = json.loads(json.dumps(self.raw_mapping))
        raw['resize']['mask_resample'] = 'BILINEAR'
        self.assertTrue(any('NEAREST' in e for e in validate_mapping(raw)))

    def test_polygon_rasterization_and_direct_class_mapping(self):
        ann = {'imgWidth': 12, 'imgHeight': 8, 'objects': [
            polygon('traffic light', [[1, 1], [4, 1], [4, 4], [1, 4]])]}
        native, stats = rasterize_native(ann, self.mapping)
        mask = to_bdd(native, self.mapping)
        self.assertEqual(native.shape, (8, 12))
        self.assertEqual(int((mask == 6).sum()), 16)
        self.assertEqual(stats['unknown_labels'], {})

    def test_deleted_non_drawable_and_license_plate_are_not_drawn(self):
        ann = {'imgWidth': 12, 'imgHeight': 8, 'objects': [
            polygon('rider', [[1, 1], [4, 1], [4, 4]], deleted=1),
            polygon('bicycle', [[5, 1], [8, 1], [8, 4]], draw=False),
            polygon('license plate', [[1, 4], [4, 4], [4, 7]]),
            polygon('car', [[8, 1], [11, 1], [11, 4]])]}
        native, stats = rasterize_native(ann, self.mapping)
        mask = to_bdd(native, self.mapping)
        self.assertFalse(np.isin(mask, [12, 18, 255]).all())
        self.assertEqual(int((mask == 12).sum()), 0)
        self.assertEqual(int((mask == 18).sum()), 0)
        self.assertGreater(int((mask == 13).sum()), 0)
        self.assertEqual(stats['skipped_deleted'], 1)
        self.assertEqual(stats['skipped_draw_false'], 1)
        self.assertEqual(stats['skipped_policy_label'], 1)

    def test_unknown_and_ambiguous_labels_become_ignore(self):
        ann = {'imgWidth': 12, 'imgHeight': 8, 'objects': [
            polygon('drivable fallback', [[1, 1], [4, 1], [4, 4], [1, 4]]),
            polygon('made up label', [[5, 1], [8, 1], [8, 4], [5, 4]])]}
        native, stats = rasterize_native(ann, self.mapping)
        mask = to_bdd(native, self.mapping)
        self.assertEqual(self.mapping.raw['labels']['drivable fallback']['bdd_train_id'], 255)
        self.assertGreater(stats['ambiguous_pixel_fraction'], 0)
        self.assertEqual(stats['unknown_labels'], {'made up label': 1})
        self.assertTrue((mask == 255).all())

    def test_later_polygons_overwrite_earlier_polygons(self):
        ann = {'imgWidth': 10, 'imgHeight': 8, 'objects': [
            polygon('road', [[1, 1], [6, 1], [6, 6], [1, 6]]),
            polygon('sidewalk', [[3, 3], [8, 3], [8, 7], [3, 7]])]}
        native, _ = rasterize_native(ann, self.mapping)
        mask = to_bdd(native, self.mapping)
        self.assertEqual(int(mask[4, 4]), 1)
        self.assertEqual(int(mask[2, 2]), 0)

    def test_letterbox_geometry_padding_and_dimensions(self):
        image = Image.new('RGB', (1280, 964), (12, 34, 56))
        mask = np.full((964, 1280), 6, dtype=np.uint8)
        out_img, out_mask, params = harmonize(image, mask, self.mapping)
        self.assertEqual(out_img.size, (1280, 720))
        self.assertEqual(out_mask.shape, (720, 1280))
        self.assertEqual(params['new_size'], [956, 720])
        self.assertEqual(params['pad_ltrb'], [162, 0, 162, 0])
        self.assertTrue((out_mask[:, :162] == 255).all())
        self.assertTrue((out_mask[:, 1118:] == 255).all())
        self.assertEqual(int((out_mask[:, 162:1118] == 6).sum()), 956 * 720)

    def test_harmonize_rejects_inconsistent_image_mask_dimensions(self):
        with self.assertRaises(RasterError):
            harmonize(Image.new('RGB', (5, 4)), np.zeros((3, 5), dtype=np.uint8), self.mapping)

    def test_nearest_resize_can_lose_a_small_target_class(self):
        image = Image.new('RGB', (2560, 720), (0, 0, 0))
        mask = np.zeros((720, 2560), dtype=np.uint8)
        mask[0, 1] = 6
        _out_img, out_mask, params = harmonize(image, mask, self.mapping)
        self.assertIn(6, params['vanished_train_ids'])
        self.assertNotIn(6, np.unique(out_mask))
        self.assertEqual(params['new_train_ids'], [])

    def test_existing_official_crosscheck_evidence_is_preserved(self):
        report = Path(__file__).parents[1] / 'outputs/harmonize_crosscheck/report.json'
        rows = json.loads(report.read_text())
        self.assertEqual(len(rows), 8)
        self.assertTrue(all(r['strict_native_eq_official_id'] for r in rows))
        self.assertTrue(all(r['strict_bdd_eq_official_csTrainId'] for r in rows))
        self.assertTrue(all(r['production_vs_official_diff_px'] == 0 for r in rows))


if __name__ == '__main__':
    unittest.main()
