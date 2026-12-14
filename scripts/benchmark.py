"""Speed / size benchmark of a run's model at the eval setting (pipeline.md §7): one test image resized to
eval_short, logits upsampled to 720x1280 + argmax, batch 1, with and without flip TTA. Training cost comes
from the run's own train_log.csv. -> results/<run>/benchmark.json

python scripts/benchmark.py --run-name segformer_b1__gpu_12g__PHU [--iters 100]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.update_leaderboard import train_hours  # noqa: E402
from src.datasets import make_dataset  # noqa: E402
from src.evaluate import load_run, predict  # noqa: E402
from src.transforms import build_transforms  # noqa: E402
from src.utils import resolve, run_dir  # noqa: E402


def timed(fn, iters, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    ts.sort()
    return {"latency_ms_mean": round(1000 * sum(ts) / iters, 2), "latency_ms_p50": round(1000 * ts[iters // 2], 2),
            "latency_ms_p90": round(1000 * ts[int(iters * 0.9)], 2), "fps": round(iters / sum(ts), 2)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--iters", type=int, default=100)
    a = ap.parse_args(argv)
    cfg, model, info = load_run(a.run_name)
    img, mask, _ = make_dataset(cfg["data"], "test", build_transforms(cfg)[1])[0]
    x, size, prec = img[None].cuda(), mask.shape[-2:], cfg["hw"]["precision"]
    best = resolve(cfg["hw"]["ckpt_root"]) / a.run_name / "best.pt"  # not ckpt_dir(): it mkdirs
    res = {"run_name": a.run_name, "gpu": torch.cuda.get_device_name(0), "precision": prec, "batch": 1,
           "input_hw": list(x.shape[-2:]), "output_hw": list(size), "iters": a.iters,
           "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
           "best_pt_mb": round(best.stat().st_size / 2**20, 1) if info["ckpt"] == "best.pt" else None}
    for tta in (False, True):
        torch.cuda.reset_peak_memory_stats()
        r = timed(lambda: predict(model, x, size, prec, tta).argmax(1), a.iters)
        r["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        res["tta" if tta else "plain"] = r
    d = run_dir(a.run_name)
    res.update(total_iters=cfg["train"]["total_iters"] or 0, train_sec_per_iter=cfg["train"]["sec_per_iter"],
               train_hours=train_hours(d))
    (d / "benchmark.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
