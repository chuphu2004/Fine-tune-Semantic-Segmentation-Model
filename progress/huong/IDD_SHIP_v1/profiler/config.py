"""Source configuration loading and validation."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import yaml

SUPPORTED_FORMATS = {'indexed_png'}
BLOCKED_FORMATS = {
    'cityscapes_polygon_json': 'polygon rasterization and overlap policy not approved (see DECISION_LOG D-005/D-008)',
}


class ConfigError(Exception):
    pass


@dataclass
class SplitSpec:
    name: str
    images: Path
    masks: Path | None


@dataclass
class SourceConfig:
    source_id: str
    path: Path
    config_hash: str
    root: Path
    archive: Path
    splits: dict
    image_suffix: str
    mask_suffix: str
    mask_mode: str
    width: int | None
    height: int | None
    ignore_value: int | None
    allowed_values: set | None
    targets: dict
    profile_splits: list
    eval_gated: bool


def _pixel_value(name, v):
    if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= 255:
        raise ConfigError(f'target {name!r}: pixel value must be an integer 0-255, got {v!r}')
    return v


def load_config(path) -> SourceConfig:
    """Load a source YAML. Paths inside it are relative to the config file's directory."""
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
    for key in ('source_id', 'format', 'splits', 'pairing', 'target_mapping'):
        if key not in d:
            raise ConfigError(f'{p}: missing required key {key!r}')
    fmt = d['format']
    if fmt in BLOCKED_FORMATS:
        raise ConfigError(f'{p}: format {fmt!r} is blocked: {BLOCKED_FORMATS[fmt]}')
    if fmt not in SUPPORTED_FORMATS:
        raise ConfigError(f'{p}: unsupported format {fmt!r}; supported: {sorted(SUPPORTED_FORMATS)}')
    if not d.get('extracted_root'):
        raise ConfigError(f'{p}: extracted_root is required (relative to the config file directory)')
    root = (p.parent / d['extracted_root']).resolve()
    splits = {}
    for name, s in (d['splits'] or {}).items():
        if not isinstance(s, dict) or 'images' not in s:
            raise ConfigError(f'{p}: split {name!r} needs an images path')
        splits[name] = SplitSpec(name, root / s['images'], root / s['masks'] if s.get('masks') else None)
    pairing = d['pairing'] or {}
    for key in ('image_suffix', 'mask_suffix'):
        if not pairing.get(key):
            raise ConfigError(f'{p}: pairing.{key} is required')
    targets = {t: _pixel_value(t, v) for t, v in (d['target_mapping'] or {}).items()}
    if not targets:
        raise ConfigError(f'{p}: target_mapping is empty')
    m = d.get('mask') or {}
    pol = d.get('policy') or {}
    allowed = m.get('allowed_values')
    profile_splits = list(pol.get('profile_splits') or ['train'])
    for s in profile_splits:
        if s not in splits:
            raise ConfigError(f'{p}: policy.profile_splits references unknown split {s!r}')
    return SourceConfig(
        source_id=str(d['source_id']), path=p.resolve(),
        config_hash=hashlib.sha256(raw).hexdigest()[:16], root=root,
        archive=(p.parent / d['archive']).resolve() if d.get('archive') else None,
        splits=splits,
        image_suffix=pairing['image_suffix'], mask_suffix=pairing['mask_suffix'],
        mask_mode=m.get('mode', 'L'), width=m.get('width'), height=m.get('height'),
        ignore_value=m.get('ignore_value'),
        allowed_values=set(allowed) if allowed is not None else None,
        targets=targets, profile_splits=profile_splits,
        eval_gated=bool(pol.get('val_test_requires_approval', True)),
    )
