"""Safe IDD pilot extraction, rasterization, letterbox harmonization and validation.

The module deliberately keeps source archive members immutable.  It writes selected
source files only under a batch directory and records provenance in the batch
manifest; it never scans or exports the full dataset.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageOps

from .archive import iter_members, is_safe_name
from .harmonize import BDD19, IGNORE, RasterError, harmonize, load_mapping, rasterize_native, rasterize_objects, to_bdd
from .polygon_config import load_polygon_config


class BatchError(ValueError):
    """The selected batch cannot be safely generated or validated."""


TARGETS = ("traffic_light", "rider", "motorcycle", "bicycle")
TARGET_SOURCE_LABELS = {
    "traffic_light": "traffic light",
    "rider": "rider",
    "motorcycle": "motorcycle",
    "bicycle": "bicycle",
}
ALLOWED_VALUES = set(range(19)) | {IGNORE}
BATCH_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")

# Cityscapes-compatible colors in BDD train-id order.  Ignore is black and is
# never used as a training class color.
PALETTE = (
    (128, 64, 128), (244, 35, 232), (70, 70, 70), (102, 102, 156),
    (190, 153, 153), (153, 153, 153), (250, 170, 30), (220, 220, 0),
    (107, 142, 35), (152, 251, 152), (70, 130, 180), (220, 20, 60),
    (255, 0, 0), (0, 0, 142), (0, 0, 70), (0, 60, 100),
    (0, 80, 100), (0, 0, 230), (119, 11, 32),
)

REPORT_FIELDS = [
    "sample_id", "selection_id", "source_id", "split", "item_id", "stem",
    "image_member", "annotation_member", "matched_classes", "verification_status",
    "mapping_version", "validation_status", "errors", "warnings",
    "intended_classes_lost", "targets_lost_after_resize", "source_width", "source_height",
    "native_width", "native_height", "output_width", "output_height", "scale",
    "new_width", "new_height", "pad_left", "pad_top", "pad_right", "pad_bottom",
    "padding_ratio", "ambiguous_pixel_ratio", "native_ignore_ratio",
    "final_valid_pixel_ratio", "final_ignore_pixel_ratio", "strict_official_diff_px",
    "unknown_labels",
]
for _class in BDD19:
    _safe = _class.replace(" ", "_")
    REPORT_FIELDS.extend((f"{_safe}_px_native", f"{_safe}_px_output"))
for _target in TARGETS:
    REPORT_FIELDS.extend((f"{_target}_objects_native", f"{_target}_objects_survived",
                          f"{_target}_objects_lost", f"{_target}_objects_occluded"))

MANIFEST_FIELDS = [
    "sample_id", "selection_id", "source_id", "split", "item_id", "stem",
    "image_member", "annotation_member", "matched_classes", "verification_status",
    "validation_status", "review_status", "qc_approved", "source_image_path",
    "source_annotation_path", "native_mask_path", "image_path", "mask_path",
    "source_image_sha256", "annotation_sha256", "native_mask_sha256", "image_sha256",
    "mask_sha256", "mapping_version",
]


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _write_bytes(path: Path, data: bytes, *, refuse_mismatch: bool = False) -> bool:
    """Write atomically; return True when a new file was written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = path.read_bytes()
        if old == data:
            return False
        if refuse_mismatch:
            raise BatchError(f"existing source file differs and will not be overwritten: {path}")
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return True


def _write_text(path: Path, text: str) -> None:
    _write_bytes(path, text.encode("utf-8"))


def _write_json(path: Path, value) -> None:
    _write_text(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def _write_csv(path: Path, fields, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def _encode_png(image: Image.Image) -> bytes:
    b = io.BytesIO()
    image.save(b, format="PNG")
    return b.getvalue()


def _safe_sample_id(row: dict) -> str:
    item_id = str(row.get("item_id") or "").strip().strip("/")
    split = str(row.get("split") or "").strip().strip("/")
    prefix = split + "/"
    relative = item_id[len(prefix):] if split and item_id.startswith(prefix) else item_id
    value = re.sub(r"[^A-Za-z0-9_.-]+", "__", relative).strip("._-")
    if not value:
        value = re.sub(r"[^A-Za-z0-9_.-]+", "__", str(row.get("stem") or "sample")).strip("._-")
    if not value:
        raise BatchError(f"cannot derive a safe sample id from item {item_id!r}")
    return value


def _source_name(member: str, sample_id: str, stem: str) -> str:
    """Keep the source suffix while making nested sequence stems unique."""
    base = PurePosixPath(member).name
    stem_base = PurePosixPath(str(stem).strip("/")).name
    suffix = base[len(stem_base):] if stem_base and base.startswith(stem_base) else "_" + base
    if not suffix or suffix == base:
        suffix = "_" + base
    return sample_id + suffix


def _read_manifest(path: Path, source_id: str) -> list[dict]:
    if not path.is_file():
        raise BatchError(f"manifest not found: {path}")
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    required = {"selection_id", "source_id", "split", "item_id", "stem", "image_member", "annotation_member"}
    if not rows:
        raise BatchError(f"manifest is empty: {path}")
    missing = sorted(required - set(rows[0]))
    if missing:
        raise BatchError(f"manifest missing required columns: {missing}")
    seen = set()
    for row in rows:
        if row.get("source_id") != source_id:
            raise BatchError(f"manifest source_id {row.get('source_id')!r} does not match {source_id!r}")
        if row.get("split") != "train":
            raise BatchError(f"only train rows are allowed in a pilot batch: {row.get('split')!r}")
        if not row.get("image_member") or not row.get("annotation_member"):
            raise BatchError(f"{row.get('item_id')}: image_member and annotation_member are required")
        for key in ("image_member", "annotation_member"):
            if not is_safe_name(row[key]):
                raise BatchError(f"unsafe archive member in manifest: {row[key]}")
        sid = _safe_sample_id(row)
        if sid in seen:
            raise BatchError(f"duplicate sample_id after sanitization: {sid}")
        seen.add(sid)
        row["sample_id"] = sid
    return rows


def _member_matches(name: str, wanted: set[str]) -> list[str]:
    parts = name.split("/")
    candidates = {"/".join(parts[i:]) for i in range(len(parts))}
    return sorted(candidates & wanted)


def _collect_members(cfg, rows: list[dict], include_data: bool):
    wanted = {r["image_member"] for r in rows} | {r["annotation_member"] for r in rows}
    actual = {}
    sizes = {}
    data = {}
    unsafe = []

    def want(name: str) -> bool:
        return bool(_member_matches(name, wanted))

    for name, size, payload, safe in iter_members(cfg.archive, want if include_data else None):
        if not safe:
            unsafe.append(name)
            continue
        matches = _member_matches(name, wanted)
        if len(matches) > 1:
            raise BatchError(f"ambiguous archive member suffix for {name}: {matches}")
        if not matches:
            continue
        key = matches[0]
        if key in actual:
            raise BatchError(f"multiple archive members match manifest path {key!r}")
        actual[key] = name
        sizes[key] = int(size)
        if include_data:
            if payload is None:
                raise BatchError(f"archive member could not be read: {name}")
            data[key] = payload
    missing = sorted(wanted - set(actual))
    return actual, sizes, data, missing, sorted(set(unsafe))


def _disk_state(required: int) -> dict:
    usage = shutil.disk_usage(".")
    return {
        "available_bytes": int(usage.free),
        "required_bytes": int(required),
        "sufficient": bool(usage.free >= required),
    }


def _batch_paths(batch_dir: Path) -> dict[str, Path]:
    return {
        "source_images": batch_dir / "source" / "images",
        "source_annotations": batch_dir / "source" / "annotations",
        "native_masks": batch_dir / "native" / "masks",
        "dataset_images": batch_dir / "dataset" / "images",
        "dataset_masks": batch_dir / "dataset" / "masks",
        "previews": batch_dir / "previews",
    }


def _prepare_dirs(batch_dir: Path) -> dict[str, Path]:
    paths = _batch_paths(batch_dir)
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def _mapping_version(mapping) -> str:
    return f"{mapping.raw.get('mapping_id', 'mapping')}@v{mapping.raw.get('version', '?')}"


def _colorize(mask: np.ndarray) -> Image.Image:
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for value, color in enumerate(PALETTE):
        rgb[mask == value] = color
    rgb[mask == IGNORE] = (0, 0, 0)
    return Image.fromarray(rgb, mode="RGB")


def _resize_for_preview(image: Image.Image, size=(320, 180)) -> Image.Image:
    return ImageOps.fit(image.convert("RGB"), size, method=Image.Resampling.BILINEAR)


def _sample_preview(sample_id: str, source: Image.Image, native: np.ndarray, out_image: Image.Image,
                    out_mask: np.ndarray, preview_dir: Path) -> None:
    tiles = [
        _resize_for_preview(source),
        _resize_for_preview(_colorize(native)),
        _resize_for_preview(out_image),
        _resize_for_preview(_colorize(out_mask)),
    ]
    panel = Image.new("RGB", (1280, 180), (0, 0, 0))
    for i, tile in enumerate(tiles):
        panel.paste(tile, (i * 320, 0))
    _write_bytes(preview_dir / "samples" / f"{sample_id}.png", _encode_png(panel))


def _contact_tile(image: Image.Image, mask: np.ndarray, train_id: int) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    selected = mask == train_id
    arr *= np.where(selected[..., None], 1.0, 0.28)
    arr[selected] = 0.55 * arr[selected] + 0.45 * np.asarray((255, 0, 0), dtype=np.float32)
    return _resize_for_preview(Image.fromarray(np.uint8(np.clip(arr, 0, 255))), (320, 180))


def _write_contact_sheets(tiles: dict[str, list[Image.Image]], preview_dir: Path, folder: str) -> None:
    for target, values in tiles.items():
        if not values:
            continue
        cols = 4
        rows = math.ceil(len(values) / cols)
        sheet = Image.new("RGB", (cols * 320, rows * 180), (0, 0, 0))
        for index, tile in enumerate(values):
            sheet.paste(tile, ((index % cols) * 320, (index // cols) * 180))
        _write_bytes(preview_dir / folder / f"{target}.png", _encode_png(sheet))


def _small_object_tile(source: Image.Image, native: np.ndarray, train_id: int) -> Image.Image | None:
    ys, xs = np.where(native == train_id)
    if not xs.size:
        return None
    margin = max(16, int(max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1) * 0.25))
    left, right = max(0, int(xs.min()) - margin), min(native.shape[1], int(xs.max()) + margin + 1)
    top, bottom = max(0, int(ys.min()) - margin), min(native.shape[0], int(ys.max()) + margin + 1)
    crop = source.convert("RGB").crop((left, top, right, bottom))
    mask_crop = _colorize(native).crop((left, top, right, bottom))
    # Fixed 320x180 tile (two 160x180 halves, aspect preserved) so the contact-sheet grid never overlaps.
    half = (160, 180)
    tile = Image.new("RGB", (320, 180), (0, 0, 0))
    tile.paste(ImageOps.pad(crop, half, method=Image.Resampling.BILINEAR, color=(0, 0, 0)), (0, 0))
    tile.paste(ImageOps.pad(mask_crop, half, method=Image.Resampling.NEAREST, color=(0, 0, 0)), (160, 0))
    return tile


def _resize_object_map(object_map: np.ndarray, params: dict, target: tuple[int, int]) -> np.ndarray:
    resized = Image.fromarray(object_map.astype(np.int32), mode="I")
    new_size = tuple(params["new_size"])
    if new_size != resized.size:
        resized = resized.resize(new_size, Image.Resampling.NEAREST)
    canvas = Image.new("I", target, 0)
    canvas.paste(resized, tuple(params["pad_ltrb"][:2]))
    return np.asarray(canvas, dtype=np.int32).copy()


def _distribution(rows: list[dict], key: str) -> dict:
    values = []
    for row in rows:
        try:
            values.append(float(row[key]))
        except (KeyError, TypeError, ValueError):
            pass
    if not values:
        return {"count": 0, "min": None, "p50": None, "max": None, "mean": None}
    return {
        "count": len(values), "min": min(values), "p50": float(np.percentile(values, 50)),
        "max": max(values), "mean": float(sum(values) / len(values)),
    }


def _base_report(row: dict, mapping_version: str) -> dict:
    return {key: "" for key in REPORT_FIELDS} | {
        "sample_id": row["sample_id"], "selection_id": row.get("selection_id", ""),
        "source_id": row.get("source_id", ""), "split": row.get("split", ""),
        "item_id": row.get("item_id", ""), "stem": row.get("stem", ""),
        "image_member": row.get("image_member", ""), "annotation_member": row.get("annotation_member", ""),
        "matched_classes": row.get("matched_classes", ""),
        "verification_status": row.get("verification_status", "unknown") or "unknown",
        "mapping_version": mapping_version, "validation_status": "invalid",
    }


def _class_id_map(mapping) -> dict[str, int]:
    result = {}
    for target, source_label in TARGET_SOURCE_LABELS.items():
        if source_label not in mapping.name_to_id:
            raise BatchError(f"mapping has no source label required by target {target}: {source_label!r}")
        result[target] = int(mapping.lut[mapping.name_to_id[source_label]])
    return result


def _process_sample(row: dict, source_image: Path, source_annotation: Path, paths: dict[str, Path], mapping,
                    do_harmonize: bool, previews: bool, target_ids: dict[str, int], report: dict,
                    object_survival: dict[str, Counter], contact_tiles: dict[str, list[Image.Image]],
                    small_tiles: dict[str, list[Image.Image]]) -> dict:
    errors, warnings = [], []
    try:
        ann = json.loads(source_annotation.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        errors.append(f"annotation_json: {exc}")
        report["errors"] = "; ".join(errors)
        return report
    try:
        with Image.open(source_image) as opened:
            opened.load()
            image = opened.copy()
        report["source_width"], report["source_height"] = image.size
        native_ids, raster_stats = rasterize_native(ann, mapping)
        if image.size != tuple(raster_stats["size"]):
            errors.append(f"size: image {list(image.size)} != annotation {raster_stats['size']}")
            report["errors"] = "; ".join(errors)
            return report
        native_mask = to_bdd(native_ids, mapping).astype(np.uint8, copy=False)
        report["native_width"], report["native_height"] = native_mask.shape[1], native_mask.shape[0]
        bad_values = sorted(set(np.unique(native_mask).tolist()) - ALLOWED_VALUES)
        if bad_values:
            errors.append(f"native_values: {bad_values}")
        native_path = paths["native_masks"] / f"{row['sample_id']}.png"
        _write_bytes(native_path, _encode_png(Image.fromarray(native_mask, mode="L")))
        report["native_mask_path"] = str(native_path)

        report["ambiguous_pixel_ratio"] = f"{float(raster_stats.get('ambiguous_pixel_fraction', 0.0)):.8f}"
        report["native_ignore_ratio"] = f"{float(np.mean(native_mask == IGNORE)):.8f}"
        for class_index, class_name in enumerate(BDD19):
            safe = class_name.replace(" ", "_")
            report[f"{safe}_px_native"] = int(np.count_nonzero(native_mask == class_index))

        object_map, object_names = rasterize_objects(ann, mapping)
        if not do_harmonize:
            for index, name in object_names.items():
                value = int(mapping.lut[mapping.name_to_id[name]])
                for target, target_id in target_ids.items():
                    if value != target_id:
                        continue
                    visible = int(np.count_nonzero(object_map == index + 1))
                    if visible:
                        report[f"{target}_objects_native"] = int(report.get(f"{target}_objects_native") or 0) + 1
                        object_survival[target]["visible"] += 1
            report["validation_status"] = "warning" if warnings else "valid"
            report["errors"] = "; ".join(errors)
            report["warnings"] = "; ".join(warnings)
            return report

        output_image, output_mask, params = harmonize(image, native_mask, mapping)
        report["output_width"], report["output_height"] = output_mask.shape[1], output_mask.shape[0]
        report["scale"] = f"{float(params['scale']):.8f}"
        report["new_width"], report["new_height"] = params["new_size"]
        report["pad_left"], report["pad_top"], report["pad_right"], report["pad_bottom"] = params["pad_ltrb"]
        target_pixels = output_mask.shape[0] * output_mask.shape[1]
        padding_pixels =target_pixels - params["new_size"][0] * params["new_size"][1]
        report["padding_ratio"] = f"{padding_pixels / target_pixels:.8f}"
        report["final_valid_pixel_ratio"] = f"{float(np.mean(output_mask != IGNORE)):.8f}"
        report["final_ignore_pixel_ratio"] = f"{float(np.mean(output_mask == IGNORE)):.8f}"
        bad_values = sorted(set(np.unique(output_mask).tolist()) - ALLOWED_VALUES)
        if bad_values:
            errors.append(f"output_values: {bad_values}")
        if params.get("new_train_ids"):
            errors.append(f"new_train_ids: {params['new_train_ids']}")
        strict_ids, _ = rasterize_native(ann, mapping, strict_official=True)
        report["strict_official_diff_px"] = int(np.count_nonzero(strict_ids != native_ids))
        unknown = raster_stats.get("unknown_labels", {})
        report["unknown_labels"] = json.dumps(unknown, sort_keys=True)
        if unknown:
            warnings.append("unknown_labels")

        for class_index, class_name in enumerate(BDD19):
            safe = class_name.replace(" ", "_")
            report[f"{safe}_px_output"] = int(np.count_nonzero(output_mask == class_index))
        for target, target_id in target_ids.items():
            native_present = int(np.count_nonzero(native_mask == target_id)) > 0
            output_present = int(np.count_nonzero(output_mask == target_id)) > 0
            if native_present and not output_present:
                warnings.append(f"target_lost_after_resize:{target}")
            if target in (row.get("matched_classes") or "").split(";") and not output_present:
                warnings.append(f"intended_class_lost:{target}")

        object_output = _resize_object_map(object_map, params, mapping.target_size)
        for index, name in object_names.items():
            value = int(mapping.lut[mapping.name_to_id[name]])
            native_visible = int(np.count_nonzero(object_map == index + 1))
            output_visible = int(np.count_nonzero(object_output == index + 1))
            for target, target_id in target_ids.items():
                if value != target_id:
                    continue
                if native_visible == 0:
                    report[f"{target}_objects_occluded"] = int(report.get(f"{target}_objects_occluded") or 0) + 1
                    object_survival[target]["occluded"] += 1
                else:
                    report[f"{target}_objects_native"] = int(report.get(f"{target}_objects_native") or 0) + 1
                    object_survival[target]["visible"] += 1
                    if output_visible:
                        report[f"{target}_objects_survived"] = int(report.get(f"{target}_objects_survived") or 0) + 1
                        object_survival[target]["survived"] += 1
                    else:
                        report[f"{target}_objects_lost"] = int(report.get(f"{target}_objects_lost") or 0) + 1
                        object_survival[target]["lost"] += 1

        output_image_path = paths["dataset_images"] / f"{row['sample_id']}.png"
        output_mask_path = paths["dataset_masks"] / f"{row['sample_id']}.png"
        _write_bytes(output_image_path, _encode_png(output_image))
        _write_bytes(output_mask_path, _encode_png(Image.fromarray(output_mask, mode="L")))
        report["image_path"] = str(output_image_path)
        report["mask_path"] = str(output_mask_path)
        if previews:
            _sample_preview(row["sample_id"], image, native_mask, output_image, output_mask, paths["previews"])
            for target, target_id in target_ids.items():
                if np.any(output_mask == target_id):
                    contact_tiles[target].append(_contact_tile(output_image, output_mask, target_id))
                tile = _small_object_tile(image, native_mask, target_id)
                if tile is not None:
                    small_tiles[target].append(tile)

        intended = [x for x in (row.get("matched_classes") or "").split(";") if x]
        lost = [target for target, target_id in target_ids.items()
                if np.any(native_mask == target_id) and not np.any(output_mask == target_id)]
        intended_lost = [target for target in lost if target in intended]
        report["targets_lost_after_resize"] = ";".join(lost)
        report["intended_classes_lost"] = ";".join(intended_lost)
        report["warnings"] = "; ".join(dict.fromkeys(warnings))
        report["errors"] = "; ".join(errors)
        report["validation_status"] = "invalid" if errors else ("warning" if warnings or intended_lost else "valid")
        return report
    except (OSError, ValueError, RasterError, KeyError, TypeError) as exc:
        errors.append(f"processing: {exc}")
        report["errors"] = "; ".join(errors)
        report["validation_status"] = "invalid"
        return report


def _report_to_manifest(report: dict, batch_dir: Path, source_paths: dict[str, Path], mapping_version: str) -> dict:
    def rel(path: Path) -> str:
        return path.relative_to(batch_dir).as_posix() if path and path.exists() else ""

    result = {key: report.get(key, "") for key in MANIFEST_FIELDS}
    result.update({
        "sample_id": report["sample_id"], "selection_id": report.get("selection_id", ""),
        "source_id": report.get("source_id", ""), "split": report.get("split", ""),
        "item_id": report.get("item_id", ""), "stem": report.get("stem", ""),
        "image_member": report.get("image_member", ""), "annotation_member": report.get("annotation_member", ""),
        "matched_classes": report.get("matched_classes", ""),
        "verification_status": report.get("verification_status", "unknown"),
        "validation_status": report.get("validation_status", ""), "review_status": "unreviewed",
        "qc_approved": "false", "mapping_version": mapping_version,
        "source_image_path": rel(source_paths["image"]), "source_annotation_path": rel(source_paths["annotation"]),
        "native_mask_path": rel(source_paths["native"]), "image_path": rel(source_paths.get("image_out")),
        "mask_path": rel(source_paths.get("mask_out")),
    })
    for key, path_key in (("source_image_sha256", "image"), ("annotation_sha256", "annotation"),
                          ("native_mask_sha256", "native"), ("image_sha256", "image_out"),
                          ("mask_sha256", "mask_out")):
        path = source_paths.get(path_key)
        result[key] = _sha_file(path) if path and path.exists() else ""
    return result


def _summary(batch_id: str, mapping, rows: list[dict], reports: list[dict], extraction: dict,
             object_survival: dict[str, Counter], batch_dir: Path, do_harmonize: bool) -> dict:
    valid_or_warning = [r for r in reports if r.get("validation_status") in ("valid", "warning")]
    counts = {
        "manifest_rows": len(rows),
        "extracted_pairs": extraction.get("extracted_pairs", 0),
        "native_masks": sum(bool(r.get("native_mask_path")) for r in reports),
        "harmonized_pairs": sum(bool(r.get("mask_path")) for r in reports),
        "valid": sum(r.get("validation_status") == "valid" for r in reports),
        "warning": sum(r.get("validation_status") == "warning" for r in reports),
        "invalid": sum(r.get("validation_status") == "invalid" for r in reports),
    }
    target_coverage = {}
    for target in TARGETS:
        target_id = _class_id_map(mapping)[target]
        target_coverage[target] = {
            "native_samples": sum(int(r.get(f"{target}_px_native") or 0) > 0 for r in valid_or_warning),
            "output_samples": sum(int(r.get(f"{target}_px_output") or 0) > 0 for r in valid_or_warning),
            "intended_samples": sum(target in (r.get("matched_classes") or "").split(";") for r in valid_or_warning),
            "lost_samples": sum(target in (r.get("targets_lost_after_resize") or "").split(";") for r in valid_or_warning),
            "train_id": target_id,
        }
    survival = {}
    for target in TARGETS:
        survival[target] = {key: int(object_survival[target][key]) for key in ("visible", "survived", "lost", "occluded")}
    invalid_codes = Counter()
    warning_codes = Counter()
    for report in reports:
        for field, counter in (("errors", invalid_codes), ("warnings", warning_codes)):
            for message in filter(None, str(report.get(field, "")).split("; ")):
                counter[message.split(":", 1)[0]] += 1
    disk_bytes = sum(p.stat().st_size for p in batch_dir.rglob("*") if p.is_file())
    return {
        "batch_id": batch_id, "mapping_version": _mapping_version(mapping),
        "target_size": list(mapping.target_size), "do_harmonize": bool(do_harmonize),
        "counts": counts, "qc_approved": False, "training_ready": False,
        "target_coverage": target_coverage, "object_survival": survival,
        "distributions": {key: _distribution(valid_or_warning, key)
                          for key in ("scale", "padding_ratio", "ambiguous_pixel_ratio",
                                      "native_ignore_ratio", "final_valid_pixel_ratio", "final_ignore_pixel_ratio")},
        "invalid_codes": dict(sorted(invalid_codes.items())),
        "warning_codes": dict(sorted(warning_codes.items())),
        "extraction": extraction, "disk_usage_bytes": disk_bytes,
        "notes": [
            "Candidate selection and this batch are not QC approval, training approval or M33 release.",
            "IDD verification status is preserved as source evidence; verified=0 is not treated as QC approval.",
            "License status remains unresolved; use is limited to the approved local research pilot.",
            "Production rasterization applies policy skips and maps unresolved ambiguous labels to ignore 255.",
        ],
    }


def run_batch(config_path, manifest_path, mapping_path, batch_id, out_root="outputs/batches", *,
              execute=False, do_harmonize=True, previews=True) -> dict:
    """Dry-run by default; execute the selected train manifest only with ``execute=True``."""
    if not BATCH_ID_RE.fullmatch(str(batch_id)):
        raise BatchError(f"invalid batch id {batch_id!r}; use letters, digits, '.', '_' or '-'")
    cfg = load_polygon_config(config_path)
    mapping = load_mapping(mapping_path)
    rows = _read_manifest(Path(manifest_path), cfg.source_id)
    batch_dir = Path(out_root) / str(batch_id)
    actual, sizes, data, missing, unsafe = _collect_members(cfg, rows, include_data=execute)
    selected_bytes = sum(sizes.values())
    required = selected_bytes * 3 + 512 * 1024 * 1024
    state = _disk_state(required)
    extraction = {
        "archive": str(cfg.archive), "selected_uncompressed_bytes": selected_bytes,
        "selected_uncompressed_mib": round(selected_bytes / 2**20, 3),
        "missing_members": missing, "unsafe_members": unsafe,
        "available_bytes": state["available_bytes"], "required_bytes": state["required_bytes"],
        "sufficient": state["sufficient"], "actual_members": len(actual),
    }
    if not execute:
        return {
            "batch_id": str(batch_id), "batch_dir": str(batch_dir), "dry_run": True,
            "planned_samples": len(rows), "selected_uncompressed_bytes": selected_bytes,
            "missing_members": missing, "unsafe_members": unsafe,
            "sufficient": state["sufficient"], "extraction": extraction,
        }
    if unsafe:
        raise BatchError(f"unsafe archive members found; extraction stopped: {unsafe[:5]}")
    if missing:
        raise BatchError(f"selected archive members are missing: {missing[:5]}")
    if not state["sufficient"]:
        raise BatchError("insufficient disk capacity for selected source and derived outputs")
    target_ids = _class_id_map(mapping)
    paths = _prepare_dirs(batch_dir)
    mapping_bytes = Path(mapping_path).read_bytes()
    mapping_copy = batch_dir / "class_mapping.yaml"
    if mapping_copy.exists() and mapping_copy.read_bytes() != mapping_bytes:
        raise BatchError(f"existing class_mapping.yaml differs: {mapping_copy}")
    _write_bytes(mapping_copy, mapping_bytes, refuse_mismatch=True)

    source_info = {}
    for row in rows:
        sid = row["sample_id"]
        image_name = _source_name(row["image_member"], sid, row.get("stem", ""))
        annotation_name = _source_name(row["annotation_member"], sid, row.get("stem", ""))
        image_path = paths["source_images"] / image_name
        annotation_path = paths["source_annotations"] / annotation_name
        image_data = data.get(row["image_member"])
        annotation_data = data.get(row["annotation_member"])
        if image_data is None or annotation_data is None:
            raise BatchError(f"archive payload missing for {sid}")
        _write_bytes(image_path, image_data, refuse_mismatch=True)
        _write_bytes(annotation_path, annotation_data, refuse_mismatch=True)
        source_info[sid] = {"image": image_path, "annotation": annotation_path,
                            "native": paths["native_masks"] / f"{sid}.png",
                            "image_out": paths["dataset_images"] / f"{sid}.png",
                            "mask_out": paths["dataset_masks"] / f"{sid}.png"}

    mapping_version = _mapping_version(mapping)
    reports = []
    object_survival = {target: Counter() for target in TARGETS}
    contact_tiles = defaultdict(list)
    small_tiles = defaultdict(list)
    for row in rows:
        report = _base_report(row, mapping_version)
        report["source_image_path"] = str(source_info[row["sample_id"]]["image"])
        report["source_annotation_path"] = str(source_info[row["sample_id"]]["annotation"])
        report = _process_sample(row, source_info[row["sample_id"]]["image"], source_info[row["sample_id"]]["annotation"],
                                 paths, mapping, do_harmonize, previews, target_ids, report,
                                 object_survival, contact_tiles, small_tiles)
        reports.append(report)

    if previews and do_harmonize:
        _write_contact_sheets(contact_tiles, paths["previews"], "contact_sheets")
        _write_contact_sheets(small_tiles, paths["previews"], "small_objects")

    manifest_rows = []
    for report, row in zip(reports, rows):
        if report["validation_status"] not in ("valid", "warning"):
            continue
        manifest_rows.append(_report_to_manifest(report, batch_dir, source_info[row["sample_id"]], mapping_version))
    report_rows = []
    for report in reports:
        report_rows.append({key: report.get(key, "") for key in REPORT_FIELDS})
    _write_csv(batch_dir / "validation_report.csv", REPORT_FIELDS, report_rows)
    _write_csv(batch_dir / "manifest.csv", MANIFEST_FIELDS, manifest_rows)

    config_record = {
        "batch_id": str(batch_id), "source_id": cfg.source_id, "split": "train",
        "source_config": str(Path(config_path)), "source_config_sha256": _sha_file(Path(config_path)),
        "selection_manifest": str(Path(manifest_path)), "selection_manifest_sha256": _sha_file(Path(manifest_path)),
        "mapping": str(Path(mapping_path)), "mapping_sha256": _sha_bytes(mapping_bytes),
        "archive": str(cfg.archive), "archive_sha256": _sha_file(cfg.archive),
        "do_harmonize": bool(do_harmonize), "previews": bool(previews),
        "mapping_version": mapping_version, "review_status": "unreviewed",
        "qc_approved": False, "training_ready": False,
    }
    _write_text(batch_dir / "batch_config.yaml", yaml.safe_dump(config_record, sort_keys=False))
    extraction["extracted_pairs"] = sum(bool(source_info[r["sample_id"]]["image"].exists() and
                                            source_info[r["sample_id"]]["annotation"].exists()) for r in rows)
    summary = _summary(str(batch_id), mapping, rows, reports, extraction, object_survival,
                       batch_dir, do_harmonize)
    _write_json(batch_dir / "batch_summary.json", summary)
    return summary


def validate_batch(batch_dir) -> dict:
    """Read-only validation of files referenced by a generated batch manifest."""
    batch_dir = Path(batch_dir)
    manifest_path = batch_dir / "manifest.csv"
    mapping_path = batch_dir / "class_mapping.yaml"
    if not manifest_path.is_file() or not mapping_path.is_file():
        raise BatchError(f"batch is missing manifest.csv or class_mapping.yaml: {batch_dir}")
    mapping = load_mapping(mapping_path)
    with manifest_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    invalid_samples, errors_by_sample = [], {}
    for row in rows:
        errors = []
        sid = row.get("sample_id", "")
        def path_for(field):
            value = row.get(field, "")
            return batch_dir / value if value else None
        source_image = path_for("source_image_path")
        native_path = path_for("native_mask_path")
        image_path = path_for("image_path")
        mask_path = path_for("mask_path")
        for field, path, hash_field in (("source_image_path", source_image, "source_image_sha256"),
                                         ("source_annotation_path", path_for("source_annotation_path"), "annotation_sha256"),
                                         ("native_mask_path", native_path, "native_mask_sha256"),
                                         ("image_path", image_path, "image_sha256"),
                                         ("mask_path", mask_path, "mask_sha256")):
            if path is None:
                continue
            if not path.is_file():
                errors.append(f"missing:{field}")
            elif row.get(hash_field) and _sha_file(path) != row[hash_field]:
                errors.append(f"hash:{field}")
        try:
            if source_image and source_image.is_file():
                with Image.open(source_image) as image:
                    source_size = image.size
                    if image.mode not in ("RGB", "RGBA"):
                        errors.append("source_mode")
            else:
                source_size = None
            if native_path and native_path.is_file():
                with Image.open(native_path) as mask_image:
                    native = np.asarray(mask_image)
                    if mask_image.mode != "L":
                        errors.append("native_mode")
                    if source_size and mask_image.size != source_size:
                        errors.append("native_dimensions")
                    if set(np.unique(native).tolist()) - ALLOWED_VALUES:
                        errors.append("native_values")
            if image_path and image_path.is_file():
                with Image.open(image_path) as image:
                    if image.mode != "RGB" or image.size != tuple(mapping.target_size):
                        errors.append("dataset_image_dimensions")
            if mask_path and mask_path.is_file():
                with Image.open(mask_path) as mask_image:
                    mask = np.asarray(mask_image)
                    if mask_image.mode != "L" or mask_image.size != tuple(mapping.target_size):
                        errors.append("dataset_mask_dimensions")
                    if set(np.unique(mask).tolist()) - ALLOWED_VALUES:
                        errors.append("dataset_mask_values")
        except (OSError, ValueError) as exc:
            errors.append(f"read:{exc}")
        if errors:
            invalid_samples.append(sid)
            errors_by_sample[sid] = errors
    return {"checked": len(rows), "valid": len(rows) - len(invalid_samples),
            "invalid": len(invalid_samples), "invalid_samples": invalid_samples,
            "errors": errors_by_sample}
