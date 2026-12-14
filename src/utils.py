"""Config merge, seeding, atomic checkpoint save, env dump, paths."""
import os
import platform
import random
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def load_yaml(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def dump_yaml(obj, path):
    Path(path).write_text(yaml.safe_dump(obj, sort_keys=False, allow_unicode=True), encoding="utf-8")


def resolve(path):
    """Relative paths in configs are relative to the repo root."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def apply_overrides(cfg, items):
    """CLI `--set hw.batch_size=2 hw.accum=4`: values parsed as YAML; unknown keys are an error."""
    for item in items:
        key, value = item.split("=", 1)
        *parents, last = key.split(".")
        node = cfg
        for k in parents:
            node = node[k]
        assert last in node, f"unknown config key: {key}"
        node[last] = yaml.safe_load(value)
    return cfg


def build_config(model_path, hw_path, run_name, overrides=()):
    cfg = {"run_name": run_name, "model_key": Path(model_path).stem, "seed": SEED,
           "data": load_yaml(ROOT / "configs/data.yaml"), "model": load_yaml(model_path),
           "hw": load_yaml(hw_path), "train": {"total_iters": None, "sec_per_iter": None}}
    return apply_overrides(cfg, overrides)


def run_dir(run_name):
    d = ROOT / "results" / run_name
    d.mkdir(parents=True, exist_ok=True)
    return d


def ckpt_dir(cfg):
    d = resolve(cfg["hw"]["ckpt_root"]) / cfg["run_name"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}


def set_rng_state(s):
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    torch.cuda.set_rng_state_all(s["cuda"])


def atomic_save(obj, path):
    """Write to <path>.tmp then rename, so an interrupted save never leaves a broken checkpoint."""
    tmp = Path(f"{path}.tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_env(path):
    import PIL
    import torchvision
    import transformers
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    Path(path).write_text("\n".join([
        f"python {platform.python_version()} ({platform.system()})",
        f"torch {torch.__version__} cuda {torch.version.cuda} cudnn {torch.backends.cudnn.version()}",
        f"torchvision {torchvision.__version__}", f"transformers {transformers.__version__}",
        f"numpy {np.__version__}", f"pillow {PIL.__version__}", f"gpu {gpu}"]) + "\n", encoding="utf-8")


def autocast(precision):
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision)
    return torch.autocast("cuda", dtype=dtype, enabled=dtype is not None)
