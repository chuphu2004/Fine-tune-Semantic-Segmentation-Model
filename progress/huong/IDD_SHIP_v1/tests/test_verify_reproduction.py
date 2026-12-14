"""Tests for verify_reproduction.py (stdlib only, synthetic manifests, no IDD data)."""
import csv
import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "verify_reproduction.py"
_spec = importlib.util.spec_from_file_location("verify_reproduction", SCRIPT)
vr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vr)

FIELDS = ["sample_id", "split", *vr.HASH_FIELDS, "mapping_version"]


def row(sid, salt="0"):
    r = {"sample_id": sid, "split": "train", "mapping_version": "idd_to_bdd100k19@v2"}
    for i, f in enumerate(vr.HASH_FIELDS):
        r[f] = f"{sid}{salt}{i}".encode().hex().ljust(64, "a")[:64]
    return r


class VerifyReproductionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.base = [row("a__1"), row("b__2"), row("c__3")]

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, rows, fields=FIELDS):
        p = self.dir / name
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        return p

    def run_cli(self, expected, actual):
        return subprocess.run([sys.executable, str(SCRIPT), "--expected", str(expected), "--actual", str(actual)],
                              capture_output=True, text=True).returncode

    def test_identical_manifests_match_exit_0(self):
        e = self.write("e.csv", self.base)
        a = self.write("a.csv", list(reversed(self.base)))  # order must not matter
        self.assertTrue(vr.compare(vr.load_manifest(e), vr.load_manifest(a))["ok"])
        self.assertEqual(self.run_cli(e, a), 0)

    def test_hex_case_and_whitespace_ignored(self):
        changed = [dict(r) for r in self.base]
        changed[0]["mask_sha256"] = " " + changed[0]["mask_sha256"].upper() + " "
        self.assertTrue(vr.compare(self.base, changed)["ok"])

    def test_missing_sample_exit_1(self):
        e = self.write("e.csv", self.base)
        a = self.write("a.csv", self.base[:2])
        res = vr.compare(vr.load_manifest(e), vr.load_manifest(a))
        self.assertEqual(res["missing"], ["c__3"])
        self.assertEqual(self.run_cli(e, a), 1)

    def test_unexpected_sample_exit_1(self):
        e = self.write("e.csv", self.base)
        a = self.write("a.csv", self.base + [row("z__9")])
        self.assertEqual(vr.compare(self.base, self.base + [row("z__9")])["unexpected"], ["z__9"])
        self.assertEqual(self.run_cli(e, a), 1)

    def test_duplicate_sample_exit_1(self):
        e = self.write("e.csv", self.base)
        a = self.write("a.csv", self.base + [row("b__2")])
        self.assertEqual(vr.compare(self.base, self.base + [row("b__2")])["duplicate_actual"], ["b__2"])
        self.assertEqual(vr.compare(self.base + [row("a__1")], self.base)["duplicate_expected"], ["a__1"])
        self.assertEqual(self.run_cli(e, a), 1)

    def test_empty_sample_id_fails(self):
        self.assertFalse(vr.compare(self.base, self.base + [row("")])["ok"])

    def test_each_hash_field_mismatch_detected(self):
        for field in vr.HASH_FIELDS:
            with self.subTest(field=field):
                changed = [dict(r) for r in self.base]
                changed[1][field] = "f" * 64
                res = vr.compare(self.base, changed)
                self.assertFalse(res["ok"])
                self.assertEqual(res["hash_mismatch_by_field"][field], 1)
                self.assertEqual(res["hash_mismatches"][0]["sample_id"], "b__2")
                e, a = self.write("e.csv", self.base), self.write("a.csv", changed)
                self.assertEqual(self.run_cli(e, a), 1)

    def test_empty_hash_is_mismatch(self):
        changed = [dict(r) for r in self.base]
        changed[0]["native_mask_sha256"] = ""
        both_empty = [dict(r) for r in self.base]
        both_empty[0]["native_mask_sha256"] = ""
        self.assertFalse(vr.compare(self.base, changed)["ok"])
        self.assertFalse(vr.compare(both_empty, both_empty)["ok"])

    def test_missing_column_exit_2(self):
        e = self.write("e.csv", self.base)
        a = self.write("a.csv", self.base, fields=[f for f in FIELDS if f != "image_sha256"])
        with self.assertRaises(vr.InputError):
            vr.load_manifest(a)
        self.assertEqual(self.run_cli(e, a), 2)

    def test_unreadable_file_exit_2(self):
        e = self.write("e.csv", self.base)
        self.assertEqual(self.run_cli(e, self.dir / "does_not_exist.csv"), 2)


if __name__ == "__main__":
    unittest.main()
