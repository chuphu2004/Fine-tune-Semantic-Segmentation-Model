"""Speed / size benchmark of a run's model at the eval setting (pipeline.md §7): one test image resized to
eval_short, logits upsampled to 720x1280 + argmax, batch 1, with and without flip TTA. Training cost comes
from the run's own train_log.csv. -> results/<run>/benchmark.json

python scripts/benchmark_vanh.py --run-name segformer_b1__gpu_12g__PHU [--iters 100]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.segformer_b0.evaluate import loader_for, load_run
from src.segformer_b0.models import logits_at
from src.segformer_b0.utils import checkpoint_dir, run_dir, write_json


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


@torch.inference_mode()
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--iters", type=int, default=100)
    a = ap.parse_args(argv)
    device = torch.device("cuda")
    cfg, model, _ = load_run(a.run_name, device)
    img, mask, _ = loader_for(cfg, "test", device).dataset[0]
    x, size, prec = img[None].to(device), mask.shape[-2:], cfg["hw"]["precision"]
    best = checkpoint_dir(a.run_name) / "best.pt"
    res = {"run_name": a.run_name, "gpu": torch.cuda.get_device_name(0), "precision": prec, "batch": 1,
           "input_hw": list(x.shape[-2:]), "output_hw": list(size), "iters": a.iters,
           "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
           "best_pt_mb": round(best.stat().st_size / 2**20, 1) if best.is_file() else None}
    for tta in (False, True):
        torch.cuda.reset_peak_memory_stats()
        r = timed(lambda: logits_at(model, x, size, prec, tta).argmax(1), a.iters)
        r["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        res["tta" if tta else "plain"] = r
    d = run_dir(a.run_name)
    write_json(d / "benchmark.json", res)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
