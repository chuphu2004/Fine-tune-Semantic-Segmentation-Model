"""Config loading for polygon-annotation sources (annotation-level profiling only; no rasterization)."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import yaml

from .config import ConfigError

POLYGON_FORMATS = {'cityscapes_polygon_json'}


@dataclass
class PolySplit:
    name: str
    images: str          # archive member prefix, no trailing slash
    annotations: str | None


@dataclass
class PolygonConfig:
    source_id: str
    output_id: str
    path: Path
    config_hash: str
    archive: Path
    splits: dict
    image_suffix: str
    annotation_suffix: str
    object_path: str
    class_field: str
    polygon_field: str
    deleted_field: str | None
    exclude_if_deleted: bool
    verified_field: str | None
    draw_field: str | None
    exclude_if_not_drawable: bool
    targets: dict        # target name -> source label string
    profile_splits: list
    eval_gated: bool


def _prefix(v):
    return str(v).strip('/') if v else None


def load_polygon_config(path) -> PolygonConfig:
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f'config not found: {p}')
    raw = p.read_bytes()
    try:
        d = yaml.safe_load(raw)
    except yaml.YAMLError as e:
        raise ConfigError(f'invalid YAML in {p}: {e}') from e
    if not isinstance(d, dict):
        raise ConfigError(f'{p}: top level must be a mapping')
    for key in ('source_id', 'format', 'archive', 'splits', 'pairing', 'annotation', 'target_mapping'):
        if key not in d:
            raise ConfigError(f'{p}: missing required key {key!r}')
    if d['format'] not in POLYGON_FORMATS:
        raise ConfigError(f'{p}: format {d["format"]!r} is not a polygon format; use the raster `profile` command')
    archive = (p.parent / d['archive']).resolve()
    if not archive.is_file():
        raise ConfigError(f'{p}: archive not found: {archive} (paths are relative to the config directory)')
    splits = {}
    for name, s in (d['splits'] or {}).items():
        if not isinstance(s, dict) or not s.get('images'):
            raise ConfigError(f'{p}: split {name!r} needs an images prefix')
        splits[name] = PolySplit(name, _prefix(s['images']), _prefix(s.get('annotations')))
    pr = d['pairing'] or {}
    for key in ('image_suffix', 'annotation_suffix'):
        if not pr.get(key):
            raise ConfigError(f'{p}: pairing.{key} is required')
    a = d['annotation'] or {}
    for key in ('object_path', 'class_field', 'polygon_field'):
        if not a.get(key):
            raise ConfigError(f'{p}: annotation.{key} is required')
    targets = {}
    for t, spec in (d['target_mapping'] or {}).items():
        lbl = spec.get('source_label') if isinstance(spec, dict) else None
        if not isinstance(lbl, str) or not lbl:
            raise ConfigError(f'{p}: target {t!r} needs a non-empty source_label')
        targets[t] = lbl
    if not targets:
        raise ConfigError(f'{p}: target_mapping is empty')
    if len(set(targets.values())) != len(targets):
        raise ConfigError(f'{p}: duplicate source_label in target_mapping')
    pol = d.get('policy') or {}
    profile_splits = list(pol.get('profile_splits') or ['train'])
    for s in profile_splits:
        if s not in splits:
            raise ConfigError(f'{p}: policy.profile_splits references unknown split {s!r}')
        if not splits[s].annotations:
            raise ConfigError(f'{p}: split {s!r} has no annotations and cannot be profiled')
    return PolygonConfig(
        source_id=str(d['source_id']), output_id=str(d.get('output_id') or d['source_id']),
        path=p.resolve(), config_hash=hashlib.sha256(raw).hexdigest()[:16], archive=archive,
        splits=splits, image_suffix=pr['image_suffix'], annotation_suffix=pr['annotation_suffix'],
        object_path=a['object_path'], class_field=a['class_field'], polygon_field=a['polygon_field'],
        deleted_field=a.get('deleted_field'), exclude_if_deleted=bool(a.get('exclude_if_deleted', True)),
        verified_field=a.get('verified_field'), draw_field=a.get('draw_field'),
        exclude_if_not_drawable=bool(a.get('exclude_if_not_drawable', False)),
        targets=targets, profile_splits=profile_splits,
        eval_gated=bool(pol.get('val_test_requires_approval', True)),
    )
