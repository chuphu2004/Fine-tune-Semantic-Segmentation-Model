"""Cấu hình, đường dẫn và ghi artifact an toàn trên local hoặc Google Drive."""

import json
import os
from pathlib import Path
import re
import tempfile

import yaml


def load_yaml(path):
    with Path(path).open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def data_config(path):
    cfg = load_yaml(path)
    # Notebook truyền đường dẫn riêng theo phiên, YAML vẫn dùng được trên máy khác.
    cfg["data_root"] = os.environ.get("M33_DATA_ROOT") or cfg["data_root"]
    if "extra_data_root" in cfg:
        cfg["extra_data_root"] = os.environ.get("M33_EXTRA_DATA_ROOT") or cfg["extra_data_root"]
    return cfg


def run_dir(name):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
        raise ValueError(f"Tên run không hợp lệ: {name!r}")
    return Path(os.environ.get("M33_RESULTS_DIR", "results")) / name


def checkpoint_dir(name):
    run_dir(name)  # Kiểm tra tên trước khi dùng làm đường dẫn.
    return Path(os.environ.get("M33_CHECKPOINT_DIR", "checkpoints")) / name


def atomic_write(path, writer):
    """Giữ bản cũ cho đến khi file tạm được ghi xong trên cùng filesystem."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    os.close(fd)
    try:
        writer(Path(temp))
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def write_json(path, value):
    atomic_write(path, lambda out: out.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    ))


def write_yaml(path, value):
    atomic_write(path, lambda out: out.write_text(
        yaml.safe_dump(value, sort_keys=False, allow_unicode=True), encoding="utf-8",
    ))
