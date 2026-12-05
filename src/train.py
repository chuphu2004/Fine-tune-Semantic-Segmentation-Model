"""Fine-tune with a time budget, minival eval, best.pt / last.pt, auto-resume (pipeline.md §3, §6).

python -m src.train --model configs/models/segformer_b1.yaml --hw configs/hw/gpu_12g.yaml --run-name <run>
                    [--set hw.batch_size=2 hw.accum=4]     # overrides, dumped into config.yaml
python -m src.train --model ... --hw ... --smoke            # smoke test pipeline.md §5 (steps 1-2)
"""
import argparse
import csv
import math
import sys
import time
from fractions import Fraction

import torch
from torch.utils.data import DataLoader, Subset

from .datasets import make_dataset
from .evaluate import eval_loader, run_eval
from .metrics import summarize
from .models import build_model, param_groups
from .transforms import build_transforms
from .utils import (atomic_save, autocast, build_config, ckpt_dir, dump_yaml, rng_state, run_dir, seed_all,
                    set_rng_state, write_env)

SAVE_EVERY_ITERS, SAVE_EVERY_SEC = 1000, 15 * 60
MEASURE_SKIP, MEASURE_ITERS = 10, 50  # sec/iter measured on iters 11..50 (first ones include cudnn warmup)
LOG_EVERY = 50
PROGRESS_EVERY = LOG_EVERY if sys.stdout.isatty() else 10  # piped (notebook run()): redrawn in place, so finer
LOG_HEADER = ["iter", "loss", "lr", "sec_per_iter", "minival_miou"]


def lr_factor(it, warmup, total, power=1.0):
    """Linear warmup, then poly decay to 0 at total. A pure function of iter, so resume needs no scheduler state."""
    if it < warmup:
        return (it + 1) / warmup
    return max(0.0, 1 - (it - warmup) / max(1, total - warmup)) ** power


def set_lr(opt, factor):
    for g in opt.param_groups:
        g["lr"] = g["initial_lr"] * factor


def make_optimizer(model, mcfg):
    groups = param_groups(model, mcfg)
    for g in groups:
        g["initial_lr"] = g["lr"]
    return torch.optim.AdamW(groups, lr=mcfg["lr"], weight_decay=mcfg["weight_decay"])


def budget_iters(hw, sec_per_iter):
    by_time = int(hw["time_budget_hours"] * 3600 * 0.85 / sec_per_iter) // 500 * 500
    return min(hw["max_iters"], by_time)


def epoch_pos(it, ipe, total):
    """Iter `it` (counted from 1) -> (epoch, k, n): it is iter k of the n iters of that 1-based epoch.
    ipe = optimizer iters per epoch as a Fraction (1625 batches / accum 2 = 812.5); the last epoch ends at total."""
    e = math.ceil(it / ipe)
    start = math.floor((e - 1) * ipe)
    return e, it - start, min(math.floor(e * ipe), total) - start


def progress_line(ep, n_ep, k, n, it, total, loss, lr, spi):
    fill = round(20 * k / n)
    return (f"[progress] epoch {ep}/{n_ep} |{'#' * fill}{'.' * (20 - fill)}| {100 * k / n:3.0f}% {k}/{n} it | "
            f"iter {it}/{total} | loss {loss:.4f} | lr {lr:.2e} | {spi:.3f} s/it | "
            f"epoch eta {(n - k) * spi / 60:.1f} min | total eta {(total - it) * spi / 3600:.2f} h")


def forever(loader):
    while True:
        yield from loader


def train_step(model, opt, scaler, batches, precision, accum, clip=None):
    opt.zero_grad(set_to_none=True)
    total = 0.0
    for _ in range(accum):
        images, masks, _ = next(batches)
        images, masks = images.cuda(non_blocking=True), masks.cuda(non_blocking=True)
        with autocast(precision):
            loss = model.compute_loss(images, masks) / accum
        scaler.scale(loss).backward()
        total += loss.item()
    if clip:
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    scaler.step(opt)
    scaler.update()
    return total


def trim_log(path, upto):
    """After a resume, drop log rows written after the checkpoint we resumed from."""
    if path.exists():
        rows = list(csv.reader(path.open(encoding="utf-8")))
        keep = [rows[0]] + [r for r in rows[1:] if int(r[0]) <= upto]
        with path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(keep)


def train(a):
    cfg = build_config(a.model, a.hw, a.run_name, a.set)
    cdir = ckpt_dir(cfg)
    last_path = cdir / "last.pt"
    last = torch.load(last_path, map_location="cpu", weights_only=False) if last_path.exists() else None
    if last:
        if a.set:
            print("WARNING: resuming - saved config wins, --set ignored:", a.set)
        cfg = last["config"]
    seed_all(cfg["seed"])
    out, hw, mcfg = run_dir(cfg["run_name"]), cfg["hw"], cfg["model"]
    precision = hw["precision"]
    model = build_model(mcfg).cuda()
    opt = make_optimizer(model, mcfg)
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    it, best, train_sec = 0, -1.0, 0.0
    if last:
        model.load_state_dict(last["model"])
        opt.load_state_dict(last["optimizer"])
        scaler.load_state_dict(last["scaler"])
        it, best, train_sec = last["iter"], last["best_miou"], last["train_seconds"]
        set_rng_state(last["rng"])
        trim_log(out / "train_log.csv", it)
        print(f"Resumed from iter {it} (best minival mIoU {best:.4f})")
        del last
    else:
        dump_yaml(cfg, out / "config.yaml")
    write_env(out / "env.txt")

    train_tf, _ = build_transforms(cfg)
    nw = hw["num_workers"]
    loader = DataLoader(make_dataset(cfg["data"], "train", train_tf), batch_size=hw["batch_size"], shuffle=True,
                        drop_last=True, num_workers=nw, pin_memory=True, persistent_workers=nw > 0)
    minival = eval_loader(cfg, "minival")
    batches = forever(loader)
    total, warmup = cfg["train"]["total_iters"], mcfg["warmup_iters"]
    log_path = out / "train_log.csv"
    new_log = not log_path.exists()
    log_file = log_path.open("a", newline="", encoding="utf-8")
    log = csv.writer(log_file)
    if new_log:
        log.writerow(LOG_HEADER)

    def save_last():
        atomic_save({"model": model.state_dict(), "optimizer": opt.state_dict(), "scaler": scaler.state_dict(),
                     "scheduler": {"type": "warmup_poly", "warmup_iters": warmup, "power": 1.0},
                     "iter": it, "best_miou": best, "total_iters": total, "train_seconds": train_sec,
                     "rng": rng_state(), "config": cfg}, last_path)

    print(f"{cfg['run_name']}: {len(loader.dataset)} train / {len(minival.dataset)} minival images, "
          f"batch {hw['batch_size']} x accum {hw['accum']}, crop {hw['crop_size']}, {precision}")
    # epochs = data seen (iter x accum x batch / dataset); approximate across resumes (the loader restarts)
    ipe = Fraction(len(loader), hw["accum"])
    model.train()
    t_save, t_win, win_loss, win_n, t_measure = time.time(), time.perf_counter(), 0.0, 0, None
    t_ep, ep_loss, ep_n = time.perf_counter(), 0.0, 0
    while total is None or it < total:
        set_lr(opt, lr_factor(it, warmup, total or 10 ** 9))
        loss = train_step(model, opt, scaler, batches, precision, hw["accum"], mcfg.get("grad_clip"))
        it, win_n, win_loss, ep_n, ep_loss = it + 1, win_n + 1, win_loss + loss, ep_n + 1, ep_loss + loss
        if total is None:  # new run: fix total_iters from the time budget (pipeline.md §3)
            if it == MEASURE_SKIP:
                t_measure = time.perf_counter()
            elif it == MEASURE_ITERS:
                spi = (time.perf_counter() - t_measure) / (MEASURE_ITERS - MEASURE_SKIP)
                total = cfg["train"]["total_iters"] = budget_iters(hw, spi)
                cfg["train"]["sec_per_iter"] = round(spi, 4)
                dump_yaml(cfg, out / "config.yaml")
                print(f"measured {spi:.3f} s/iter -> total_iters {total} (~{total * spi / 3600:.1f} h)")
                if total < 8000:
                    print("WARNING: total_iters < 8000 (pipeline.md §3 minimum): raise time_budget_hours or "
                          "use a smaller model/crop.")
        if total:  # unknown during the first MEASURE_ITERS of a new run
            ep, k, n = epoch_pos(it, ipe, total)
            n_ep = math.ceil(total / ipe)
            if it % PROGRESS_EVERY == 0 or k == n:
                spi = (time.perf_counter() - t_win) / win_n
                print(progress_line(ep, n_ep, k, n, it, total, win_loss / win_n, opt.param_groups[0]["lr"], spi),
                      flush=True)
            if k == n:
                print(f"epoch {ep}/{n_ep} done | iter {it}/{total} | mean loss {ep_loss / ep_n:.4f} | "
                      f"{(time.perf_counter() - t_ep) / 60:.1f} min", flush=True)
                t_ep, ep_loss, ep_n = time.perf_counter(), 0.0, 0
        row = None
        if it % LOG_EVERY == 0:
            spi = (time.perf_counter() - t_win) / win_n
            train_sec += spi * win_n
            lr = opt.param_groups[0]["lr"]
            row = [it, round(win_loss / win_n, 5), f"{lr:.3e}", round(spi, 4), ""]
            t_win, win_loss, win_n = time.perf_counter(), 0.0, 0
        t_pause = time.perf_counter()
        if it % hw["eval_interval"] == 0 or it == total:
            miou = summarize(run_eval(model, minival, precision))["miou"]
            model.train()
            if miou > best:
                best = miou
                atomic_save({"model": model.state_dict(), "config": cfg, "iter": it, "miou": miou}, cdir / "best.pt")
            print(f"iter {it}: minival mIoU {miou:.4f} (best {best:.4f})", flush=True)
            row = row or [it, "", "", "", ""]
            row[4] = round(miou, 5)
        if row:
            log.writerow(row)
            log_file.flush()
        if it % SAVE_EVERY_ITERS == 0 or time.time() - t_save > SAVE_EVERY_SEC or it == total:
            save_last()
            t_save = time.time()
        t_win += time.perf_counter() - t_pause  # eval/save time is not training time
        t_ep += time.perf_counter() - t_pause
    log_file.close()
    print(f"done: {it} iters, best minival mIoU {best:.4f}, checkpoints in {cdir}")


def smoke(a):
    """pipeline.md §5: [1] one step at the profile's batch/crop/precision, [2] overfit 8 images in 300 iters."""
    cfg = build_config(a.model, a.hw, a.run_name or "smoke", a.set)
    seed_all(cfg["seed"])
    hw, precision = cfg["hw"], cfg["hw"]["precision"]
    model = build_model(cfg["model"]).cuda().train()
    opt = make_optimizer(model, cfg["model"])
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    train_tf, eval_tf = build_transforms(cfg)
    torch.cuda.reset_peak_memory_stats()
    loader = DataLoader(make_dataset(cfg["data"], "train", train_tf), batch_size=hw["batch_size"], shuffle=True)
    loss = train_step(model, opt, scaler, forever(loader), precision, hw["accum"], cfg["model"].get("grad_clip"))
    print(f"[1] OK one step: loss {loss:.3f}, peak GPU memory {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB "
          f"(batch {hw['batch_size']} x accum {hw['accum']}, crop {hw['crop_size']}, {precision})")

    eight = Subset(make_dataset(cfg["data"], "train", eval_tf), range(8))  # no augmentation: pure overfit
    miou8 = lambda: summarize(run_eval(model, DataLoader(eight, batch_size=hw["batch_size"]), precision))["miou"]
    before = miou8()
    model.train()
    set_lr(opt, 1.0)
    batches = forever(DataLoader(eight, batch_size=hw["batch_size"], shuffle=True))
    for i in range(300):
        loss = train_step(model, opt, scaler, batches, precision, 1, cfg["model"].get("grad_clip"))
        if (i + 1) % 100 == 0:
            print(f"    overfit iter {i + 1}: loss {loss:.4f}", flush=True)
    after = miou8()
    ok = after > 0.6
    print(f"[2] {'OK' if ok else 'FAIL'} overfit 8 images: mIoU {before:.3f} -> {after:.3f} (need > 0.6)")
    print("[3] run separately: python -m src.evaluate --model <cfg> --pretrained-only --split minival")
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--hw", required=True)
    ap.add_argument("--run-name")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides key=value, e.g. hw.batch_size=2")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    assert torch.cuda.is_available(), "CUDA GPU required"
    if a.smoke:
        return smoke(a)
    assert a.run_name, "--run-name required (<model>__<hw>__<initials>)"
    train(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
