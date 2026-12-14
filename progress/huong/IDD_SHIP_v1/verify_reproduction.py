#!/usr/bin/env python3
"""Compare an original batch manifest with a rebuilt one, keyed by sample_id.

Checks:
  * missing samples     (in --expected, not in --actual)
  * unexpected samples  (in --actual, not in --expected)
  * duplicate or empty sample_id in either manifest
  * per-sample SHA-256: source image, annotation, native mask,
    harmonized image, harmonized mask

An empty hash on either side counts as a mismatch (it cannot be verified).
Hex digests are compared case-insensitively after stripping whitespace.

Exit codes:
  0  every expected sample is present exactly once and all five hashes match
  1  any missing / unexpected / duplicate / empty-id sample or hash mismatch
  2  input error (unreadable file, missing required column)

Read-only and stdlib-only. It compares manifest metadata; it does NOT re-hash
files on disk. Run `python -m profiler validate-batch --batch-dir <rebuilt>`
first to confirm the rebuilt files match their own manifest.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

KEY = "sample_id"
HASH_FIELDS = (
    "source_image_sha256",
    "annotation_sha256",
    "native_mask_sha256",
    "image_sha256",
    "mask_sha256",
)
EXIT_OK, EXIT_MISMATCH, EXIT_INPUT_ERROR = 0, 1, 2


class InputError(Exception):
    """Raised when a manifest cannot be read or lacks required columns."""


def load_manifest(path):
    p = Path(path)
    try:
        with p.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames or []
            missing = [c for c in (KEY,) + HASH_FIELDS if c not in fields]
            if missing:
                raise InputError(f"{p}: missing required column(s): {', '.join(missing)}")
            return list(reader)
    except OSError as exc:
        raise InputError(f"cannot read {p}: {exc}") from exc


def _index(rows):
    ids = [(r.get(KEY) or "").strip() for r in rows]
    empty = sum(1 for i in ids if not i)
    dups = sorted(k for k, c in Counter(i for i in ids if i).items() if c > 1)
    first = {}
    for sid, row in zip(ids, rows):
        if sid and sid not in first:
            first[sid] = row
    return first, dups, empty


def _norm(value):
    return (value or "").strip().lower()


def compare(expected_rows, actual_rows):
    exp, dup_exp, empty_exp = _index(expected_rows)
    act, dup_act, empty_act = _index(actual_rows)
    missing = sorted(set(exp) - set(act))
    unexpected = sorted(set(act) - set(exp))
    mismatches = []
    for sid in sorted(set(exp) & set(act)):
        for field in HASH_FIELDS:
            e, a = _norm(exp[sid].get(field)), _norm(act[sid].get(field))
            if not e or not a or e != a:
                mismatches.append({"sample_id": sid, "field": field, "expected": e, "actual": a})
    per_field = {f: sum(1 for m in mismatches if m["field"] == f) for f in HASH_FIELDS}
    ok = not (missing or unexpected or dup_exp or dup_act or empty_exp or empty_act or mismatches)
    return {
        "ok": ok,
        "expected_rows": len(expected_rows),
        "actual_rows": len(actual_rows),
        "compared_samples": len(set(exp) & set(act)),
        "missing": missing,
        "unexpected": unexpected,
        "duplicate_expected": dup_exp,
        "duplicate_actual": dup_act,
        "empty_id_expected": empty_exp,
        "empty_id_actual": empty_act,
        "hash_mismatch_count": len(mismatches),
        "hash_mismatch_by_field": per_field,
        "hash_mismatches": mismatches,
    }


def _print_human(result, limit):
    def show(label, items):
        print(f"{label}: {len(items)}")
        for item in items[:limit]:
            print(f"  - {item}")
        if len(items) > limit:
            print(f"  ... {len(items) - limit} more (use --json for the full list)")

    print(f"expected rows: {result['expected_rows']}  actual rows: {result['actual_rows']}  "
          f"compared: {result['compared_samples']}")
    show("missing samples", result["missing"])
    show("unexpected samples", result["unexpected"])
    show("duplicate sample_id (expected)", result["duplicate_expected"])
    show("duplicate sample_id (actual)", result["duplicate_actual"])
    print(f"empty sample_id: expected={result['empty_id_expected']} actual={result['empty_id_actual']}")
    print(f"hash mismatches: {result['hash_mismatch_count']}")
    for field, count in result["hash_mismatch_by_field"].items():
        print(f"  {field}: {count}")
    for m in result["hash_mismatches"][:limit]:
        print(f"  - {m['sample_id']} {m['field']}: expected={m['expected'] or '<empty>'} "
              f"actual={m['actual'] or '<empty>'}")
    print("RESULT: MATCH" if result["ok"] else "RESULT: MISMATCH")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--expected", required=True, help="original manifest.csv shipped in outputs/batches/<batch>/")
    parser.add_argument("--actual", required=True, help="rebuilt manifest.csv, e.g. outputs/rebuilt/<batch>/manifest.csv")
    parser.add_argument("--json", action="store_true", help="print the full result as JSON")
    parser.add_argument("--limit", type=int, default=20, help="max items listed per category (human output)")
    args = parser.parse_args(argv)
    try:
        result = compare(load_manifest(args.expected), load_manifest(args.actual))
    except InputError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return EXIT_INPUT_ERROR
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        _print_human(result, max(args.limit, 0))
    return EXIT_OK if result["ok"] else EXIT_MISMATCH


if __name__ == "__main__":
    sys.exit(main())
