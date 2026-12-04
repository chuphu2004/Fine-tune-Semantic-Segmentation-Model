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


def with_data_root(cfg):
    """Dùng đường dẫn dữ liệu của máy hiện tại mà không sửa cấu hình đã lưu."""
    return {**cfg, "data_root": os.environ.get("M33_DATA_ROOT") or cfg["data_root"]}


def data_config(path):
    return with_data_root(load_yaml(path))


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
