"""Fine-tune SegFormer, chọn best.pt trên minival và tự resume từ last.pt."""

import argparse
import csv
import json
from importlib import metadata
import math
import os
from pathlib import Path
import random
from time import monotonic

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler, Subset

from .constants import CLASS_NAMES, IGNORE, NUM_CLASSES
from .datasets import BDDSegDataset, read_mask, sample_signature, validate_splits
from .evaluate import loader_for, measure, save_metrics
from .metrics import summarize
from .models import (blv_perturb, blv_scale, build_model, logits_at, loss_sum, lovasz_softmax_loss,
                     ohem_ce_loss, soft_dice_loss)
from .transforms import SegTransform
from .utils import atomic_write, checkpoint_dir, data_config, load_yaml, run_dir, write_json, write_yaml

LOG_FIELDS = ("iter", "loss", "lr", "sec_per_iter", "minival_miou")


def format_duration(seconds):
    hours, seconds = divmod(math.ceil(seconds), 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def format_progress(phase, completed, total, elapsed, sec_per_step=None, images_per_step=None,
                    steps_per_epoch=None, target_epochs=None):
    if total is None:
        position = f"{completed}/? bước"
    else:
        fraction = min(completed / total, 1)
        filled = int(fraction * 20)
        bar = "█" * filled + "░" * (20 - filled)
        position = f"[{bar}] {fraction:6.2%} | {completed}/{total} bước"

    parts = [f"{phase} · {position}"]
    if steps_per_epoch:
        epoch = completed / steps_per_epoch
        if target_epochs is not None:
            parts.append(f"Epoch {min(epoch, target_epochs):.2f}/{target_epochs}")
        else:
            target_epoch = f"{total / steps_per_epoch:.2f}" if total is not None else "?"
            parts.append(f"Epoch ≈ {epoch:.2f}/{target_epoch}")
    parts.append(f"Đã train {format_duration(elapsed)}")
    if sec_per_step:
        parts.append(f"{sec_per_step:.3f} s/bước")
        if images_per_step:
            parts.append(f"{images_per_step / sec_per_step:.1f} ảnh/s")
        if total is not None:
            parts.append(f"Còn ~{format_duration(max(total - completed, 0) * sec_per_step)}")
    return " | ".join(parts)


class EpochSamples(Sampler):
    """Xáo trộn theo epoch và bắt đầu đúng batch mà last.pt đã lưu."""

    def __init__(self, size, count, seed, epoch, offset):
        self.size, self.count = size, count
        self.seed, self.epoch, self.offset = seed, epoch, offset

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        indices = torch.randperm(self.size, generator=generator).tolist()
        for index in indices[self.offset:self.count]:
            yield index, (self.seed + self.epoch) * self.size + index

    def __len__(self):
        return self.count - self.offset


def training_batches(dataset, hw, seed, consumed, device):
    size, batch = len(dataset), hw["batch_size"]
    batches_per_epoch = math.ceil(size / batch) if hw.get("eval_each_epoch") else size // batch
    if not batches_per_epoch:
        raise ValueError(f"Có {size} ảnh train nhưng batch = {batch}. Hãy kiểm tra split hoặc giảm batch.")
    epoch, offset = divmod(consumed, batches_per_epoch)
    while True:
        sampler = EpochSamples(size, min(size, batches_per_epoch * batch), seed, epoch, offset * batch)
        loader = DataLoader(
            dataset, sampler=sampler, batch_size=batch, num_workers=hw["num_workers"],
            pin_memory=device.type == "cuda",
            generator=torch.Generator().manual_seed(seed + epoch),
        )
        yield from loader
        epoch, offset = epoch + 1, 0


def set_lr(optimizer, iteration, warmup, total, schedule="linear", min_lr_ratio=0.05):
    if iteration < warmup:
        factor = (iteration + 1) / warmup
    elif total is None:
        factor = 1.0
    elif schedule == "cosine":
        progress = min(1.0, max(0.0, (iteration - warmup) / max(1, total - warmup)))
        factor = min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
    elif schedule == "linear":
        factor = max(0.0, (total - iteration) / max(1, total - warmup))
    else:
        raise ValueError(f"Lịch LR chưa được hỗ trợ: {schedule}")
    for group in optimizer.param_groups:
        group["lr"] = group["base_lr"] * factor


def make_optimizer(model, config):
    lr = config["lr"]
    groups = [
        {"params": model.segformer.parameters(), "base_lr": lr},
        {"params": model.decode_head.parameters(), "base_lr": lr * config["head_lr_mult"]},
    ]
    return torch.optim.AdamW(groups, lr=lr, weight_decay=config["weight_decay"])


def resolve_class_weights(cfg, samples, signature=None):
    """Tính CE thường hoặc đọc trọng số đã chốt từ thống kê train."""
    loss = cfg["model"]["loss"]
    if loss in ("ce", "ce_dice", "ce_lovasz", "ohem_ce_dice"):
        return None
    if loss != "weighted_ce":
        raise ValueError(f"Loss chưa được hỗ trợ: {loss}")

    if "class_weights" not in cfg:
        stats = run_dir("data_stats")
        summary = json.loads((stats / "summary.json").read_text(encoding="utf-8"))
        if summary.get("train_sha256") != (signature or sample_signature(samples)):
            raise ValueError("Thống kê không khớp split và mask train. Chạy lại scripts.class_stats_vanh.")
        weights = json.loads((stats / "class_weights.json").read_text(encoding="utf-8"))
        # File lưu theo tên lớp, còn Cross-Entropy nhận trọng số theo thứ tự trainId.
        cfg["class_weights"] = [weights[name] for name in CLASS_NAMES]
    weights = torch.tensor(cfg["class_weights"], dtype=torch.float32)
    if weights.shape != (NUM_CLASSES,) or not torch.isfinite(weights).all() or not (weights > 0).all():
        raise ValueError("Cần 19 class weights hữu hạn và dương.")
    return weights


def aux_loss_spec(mcfg):
    loss = mcfg["loss"]
    if loss == "ce_dice":
        weight = float(mcfg.get("dice_weight", 0.25))
    elif loss == "ohem_ce_dice":
        weight = float(mcfg.get("dice_weight", 0.25))
    elif loss == "ce_lovasz":
        weight = float(mcfg.get("lovasz_weight", 0.50))
    else:
        return None, 0.0, {}
    if not 0.0 < weight < 1.0:
        raise ValueError(f"Trọng số loss phụ phải nằm trong khoảng (0, 1): {weight}")
    extra = {}
    if loss == "ohem_ce_dice":
        extra["ohem_thresh"] = float(mcfg.get("ohem_thresh", 0.7))
        extra["ohem_min_kept"] = int(mcfg.get("ohem_min_kept", 100000))
    return loss, weight, extra


def count_class_pixels(samples, shape):
    """Pixels per trainId over the train masks, ignore index excluded."""
    counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    for _, _, mask_path in samples:
        counts += np.bincount(read_mask(mask_path, shape).ravel(), minlength=256)[:NUM_CLASSES]
    return counts.tolist()


def resolve_blv(cfg, samples, device):
    """Return (scale, sigma) when the model config enables BLV, else None."""
    blv = cfg["model"].get("blv") or {}
    if not blv.get("enabled"):
        return None
    sigma = float(blv.get("sigma", 4))
    if sigma <= 0:
        raise ValueError(f"blv.sigma phải dương: {sigma}")
    # Số pixel được lưu vào config nên resume không phải đọc lại mask.
    if "blv_class_pixels" not in cfg:
        print(f"BLV: đếm pixel theo lớp trên {len(samples)} mask train...", flush=True)
        cfg["blv_class_pixels"] = count_class_pixels(samples, cfg["data"]["orig_size"])
    scale = blv_scale(cfg["blv_class_pixels"]).to(device)
    print("BLV bật | sigma " + f"{sigma:g} | scale: "
          + ", ".join(f"{name} {value:.2f}" for name, value in zip(CLASS_NAMES, scale.tolist())), flush=True)
    return scale, sigma


def step(model, optimizer, scaler, batches, precision, device, class_weights=None, aux_spec=(None, 0.0, {}),
         blv=None):
    aux_kind, aux_weight, aux_extra = aux_spec
    perturb = None if blv is None else (lambda logits: blv_perturb(logits, *blv))
    valid = [masks.ne(IGNORE) for _, masks, _ in batches]
    if class_weights is None:
        amounts = [int(pixels.sum()) for pixels in valid]
        loss_weights = None
    else:
        # Với weighted CE, chuẩn hóa bằng tổng trọng số pixel qua các micro-batch.
        amounts = [
            float(torch.bincount(masks[pixels], minlength=NUM_CLASSES).float() @ class_weights)
            for (_, masks, _), pixels in zip(batches, valid)
        ]
        loss_weights = class_weights.to(device)
    normalizer = sum(amounts)
    optimizer.zero_grad(set_to_none=True)
    if normalizer == 0:
        return 0.0
    total_loss = torch.zeros((), device=device)
    for (images, masks, _), amount in zip(batches, amounts):
        if amount == 0:
            continue
        images, masks = images.to(device, non_blocking=True), masks.to(device, non_blocking=True)
        if aux_kind == "ohem_ce_dice":
            logits = logits_at(model, images, masks.shape[-2:], precision)
            if perturb is not None:
                logits = perturb(logits)
            scale = amount / normalizer
            ce_term = ohem_ce_loss(
                logits, masks,
                thresh=aux_extra.get("ohem_thresh", 0.7),
                min_kept=aux_extra.get("ohem_min_kept", 100000),
            ) * scale
            dice_term = soft_dice_loss(logits, masks) * scale
            loss = (1.0 - aux_weight) * ce_term + aux_weight * dice_term
        elif aux_weight > 0.0:
            ce_sum, logits = loss_sum(model, images, masks, precision, loss_weights,
                                      return_logits=True, perturb=perturb)
            ce_term = ce_sum / normalizer
            aux_fn = lovasz_softmax_loss if aux_kind == "ce_lovasz" else soft_dice_loss
            aux_term = aux_fn(logits, masks) * (amount / normalizer)
            loss = (1.0 - aux_weight) * ce_term + aux_weight * aux_term
        else:
            loss = loss_sum(model, images, masks, precision, loss_weights, perturb=perturb) / normalizer
        scaler.scale(loss).backward()
        total_loss += loss.detach()
    scaler.step(optimizer)
    scaler.update()
    return float(total_loss)


def init_ema(model, progress=None):
    if progress and progress.get("ema_model"):
        device = next(model.parameters()).device
        return {k: v.to(device=device, dtype=torch.float32 if v.is_floating_point() else v.dtype).clone()
                for k, v in progress["ema_model"].items()}
    return {k: (v.detach().float().clone() if v.is_floating_point() else v.detach().clone())
            for k, v in model.state_dict().items()}


@torch.no_grad()
def update_ema(ema_state, model, decay):
    for k, v in model.state_dict().items():
        if v.is_floating_point():
            ema_state[k].mul_(decay).add_(v.detach().float(), alpha=1.0 - decay)
        else:
            ema_state[k].copy_(v)


def measure_with_ema(model, ema_state, loader, precision, device):
    backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
    try:
        model.load_state_dict({k: v.to(dtype=backup[k].dtype) for k, v in ema_state.items()})
        return measure(model, loader, precision, device)
    finally:
        model.load_state_dict(backup)

def write_log(path, iteration):
    rows = []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as stream:
            rows = [row for row in csv.DictReader(stream) if int(row["iter"]) <= iteration]

    def writer(temp):
        with temp.open("w", newline="", encoding="utf-8") as stream:
            output = csv.DictWriter(stream, fieldnames=LOG_FIELDS)
            output.writeheader()
            output.writerows(rows)

    atomic_write(path, writer)


def run_config(args):
    hw = load_yaml(args.hw)
    # Lưu epoch ngoài hw để các run cố định bằng --max-iters cũ vẫn resume được.
    default_epochs = hw.pop("epochs", None)
    epochs = args.epochs if args.epochs is not None else default_epochs
    if args.max_iters is not None:
        epochs = None
    if epochs is not None and (type(epochs) is not int or epochs < 1):
        raise ValueError("Số epoch phải là số nguyên dương.")
    cfg = {
        "run_name": args.run_name, "model": load_yaml(args.model), "hw": hw,
        "data": data_config(args.data), "pretrained_only": False, "seed": 42,
        "total_iters": args.max_iters, "target_epochs": epochs, "timing_seconds": 0.0,
    }
    if getattr(args, "init_from", None):
        cfg["init_from"] = args.init_from
    return cfg


def load_init_snapshot(spec):
    """Nạp trọng số model từ run cũ hoặc file .pt cho fine-tune giai đoạn 2."""
    candidate = Path(spec)
    path = candidate if candidate.is_file() else checkpoint_dir(spec) / "best.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy checkpoint khởi tạo: {path}")
    return torch.load(path, map_location="cpu", weights_only=True), path

def new_scaler(device, precision):
    return torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and precision == "fp16")


def smoke(args, device):
    print("Smoke test: nạp model và kiểm tra bước train đầu.", flush=True)
    cfg = run_config(args)
    data, hw, mcfg = cfg["data"], cfg["hw"], cfg["model"]
    augmented = BDDSegDataset(data, "train", SegTransform(data, hw, train=True))
    weights = resolve_class_weights(cfg, augmented.samples)
    aux_spec = aux_loss_spec(mcfg)
    blv = resolve_blv(cfg, augmented.samples, device)
    if len(augmented) < 8:
        raise ValueError("Smoke test cần ít nhất 8 ảnh có mask.")
    model = build_model(mcfg).to(device)
    optimizer, scaler = make_optimizer(model, mcfg), new_scaler(device, hw["precision"])
    batch_stream = training_batches(augmented, hw, cfg["seed"], 0, device)
    loss = step(model, optimizer, scaler, [next(batch_stream) for _ in range(hw["accum"])],
                hw["precision"], device, weights, aux_spec, blv)
    batch_stream.close()
    if not math.isfinite(loss):
        raise ValueError("Loss không hữu hạn ở bước train đầu.")

    # Tắt augmentation để kiểm tra model học được trên đúng 8 ảnh, không dùng test.
    plain = BDDSegDataset(data, "train", SegTransform(data, hw))
    eight = Subset(plain, list(range(8)))
    loader = DataLoader(eight, batch_size=min(hw["eval_batch_size"], 8))
    print("Smoke test: chấm 8 ảnh trước khi train thử.", flush=True)
    before = summarize(measure(model, loader, hw["precision"], device))["miou"]
    model.train()
    set_lr(optimizer, mcfg["warmup_iters"], mcfg["warmup_iters"], None)
    iterator = iter(loader)
    start = monotonic()
    interval_start = start
    interval_step = 0
    print(format_progress("Smoke", 0, args.smoke_iters, 0), flush=True)
    for iteration in range(1, args.smoke_iters + 1):
        batch = next(iterator, None)
        if batch is None:
            iterator = iter(loader)
            batch = next(iterator)
        step(model, optimizer, scaler, [batch], hw["precision"], device, weights, aux_spec, blv)
        if iteration % 25 == 0 or iteration == args.smoke_iters:
            now = monotonic()
            speed = (now - interval_start) / (iteration - interval_step)
            print(format_progress("Smoke", iteration, args.smoke_iters, now - start, speed), flush=True)
            interval_start, interval_step = now, iteration
    print("Smoke test: chấm lại 8 ảnh.", flush=True)
    after = summarize(measure(model, loader, hw["precision"], device))["miou"]
    print(f"Smoke test: loss {loss:.4f} | mIoU 8 ảnh {before:.2%} → {after:.2%}", flush=True)
    if after <= 0.6:
        raise ValueError("Smoke test cần mIoU > 60% trên 8 ảnh train sau overfit.")


def train(args, device):
    print(f"Train: chuẩn bị dữ liệu và checkpoint cho {args.run_name}.", flush=True)
    cfg = run_config(args)
    out = run_dir(args.run_name)
    checkpoints = checkpoint_dir(args.run_name)
    last_path, best_path = checkpoints / "last.pt", checkpoints / "best.pt"
    progress = torch.load(last_path, map_location="cpu", weights_only=True) if last_path.exists() else None
    if progress:
        for key in ("run_name", "model", "data", "hw", "seed"):
            if cfg[key] != progress["config"][key]:
                raise ValueError(f"Config resume đổi mục {key}. Dùng cùng config hoặc đổi run-name.")
        if cfg.get("init_from") != progress["config"].get("init_from"):
            raise ValueError("Không đổi --init-from khi resume. Hãy dùng cùng cấu hình hoặc tạo run mới.")
        if cfg["target_epochs"] != progress["config"].get("target_epochs"):
            raise ValueError("Không đổi ngân sách epoch khi resume. Hãy dùng lịch cũ hoặc tạo run mới.")
        if args.max_iters is not None and args.max_iters != progress["config"]["total_iters"]:
            raise ValueError("Không đổi --max-iters khi resume. Hãy tạo run mới.")
        cfg = progress["config"]
    elif best_path.exists() or (out / "metrics_test.json").exists():
        raise ValueError("Run đã có kết quả nhưng thiếu last.pt. Kiểm tra thư mục checkpoint hoặc đổi run-name.")

    data, hw, mcfg = cfg["data"], cfg["hw"], cfg["model"]
    validate_splits(data["splits_dir"], data.get("train_split", "train"))
    dataset = BDDSegDataset(data, "train", SegTransform(data, hw, train=True))
    exact_epochs = bool(hw.get("eval_each_epoch"))
    batches_per_epoch = (math.ceil(len(dataset) / hw["batch_size"]) if exact_epochs
                         else len(dataset) // hw["batch_size"])
    if not batches_per_epoch:
        raise ValueError("Batch train lớn hơn số ảnh trong dataset.")
    accum = hw["accum"]
    target_epochs = cfg.get("target_epochs")
    target_batches = target_epochs * batches_per_epoch if target_epochs is not None else None
    steps_per_epoch = math.ceil(batches_per_epoch / accum) if exact_epochs else batches_per_epoch / accum
    if exact_epochs and target_epochs is None:
        raise ValueError("Chấm cuối mỗi epoch cần số epoch cụ thể.")
    if exact_epochs:
        cfg["total_iters"] = target_epochs * steps_per_epoch
    elif target_batches is not None:
        cfg["total_iters"] = (target_batches + accum - 1) // accum
    signature = sample_signature(dataset.samples)
    if progress and signature != progress["train_sha256"]:
        raise ValueError("Ảnh hoặc mask train đã đổi. Hãy dùng dữ liệu cũ hoặc tạo run mới.")
    weights = resolve_class_weights(cfg, dataset.samples, signature)
    aux_spec = aux_loss_spec(mcfg)
    blv = resolve_blv(cfg, dataset.samples, device)
    lr_schedule = mcfg.get("lr_schedule", "linear")
    min_lr_ratio = float(mcfg.get("min_lr_ratio", 0.05))
    ema_decay = float(mcfg.get("ema_decay", 0.0))

    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    init_snapshot = progress
    if init_snapshot is None and cfg.get("init_from"):
        init_snapshot, init_path = load_init_snapshot(cfg["init_from"])
        print(f"Khởi tạo trọng số giai đoạn 2 từ {init_path}", flush=True)
    model = build_model(mcfg, init_snapshot).to(device)
    if init_snapshot is not progress:
        del init_snapshot
    ema_state = init_ema(model, progress) if ema_decay > 0.0 else None
    model_device = next(model.parameters()).device
    hardware = torch.cuda.get_device_name(model_device) if model_device.type == "cuda" else "CPU"
    print(f"Model train đã nạp trên {model_device} · {hardware}", flush=True)
    optimizer, scaler = make_optimizer(model, mcfg), new_scaler(device, hw["precision"])
    iteration, best, train_seconds = 0, -1.0, 0.0
    pending_minival = None
    if progress:
        optimizer.load_state_dict(progress["optimizer"])
        scaler.load_state_dict(progress["scaler"])
        iteration, best, train_seconds = progress["iter"], progress["best_miou"], progress["train_seconds"]
        torch.set_rng_state(progress["cpu_rng"])
        if device.type == "cuda" and progress["cuda_rng"] is not None:
            torch.cuda.set_rng_state(progress["cuda_rng"], device)
        # Nếu phiên ngắt ngay sau khi ghi last.pt, hoàn tất giao dịch best.pt đang chờ.
        if progress["new_best"]:
            if not best_path.exists() or best_path.stat().st_mtime <= last_path.stat().st_mtime:
                persist_best(best_path, progress)
            report = out / "metrics_minival.json"
            if not report.exists() or json.loads(report.read_text(encoding="utf-8"))["iter"] != iteration:
                pending_minival = progress["best_matrix"].numpy()
        print(f"Resume từ iter {iteration}, best minival {best:.2%}")
        del progress

    if not last_path.exists():
        cfg["code_commit"] = os.environ.get("M33_CODE_COMMIT", "N/A")
    cfg["train_images"] = len(dataset)
    cfg["train_sha256"] = signature
    out.mkdir(parents=True, exist_ok=True)
    write_yaml(out / "config.yaml", cfg)
    log_path = out / "train_log.csv"
    write_log(log_path, iteration)
    packages = ("torch", "transformers", "numpy", "Pillow")
    (out / "env.txt").write_text(
        "\n".join(f"{name}=={metadata.version(name)}" for name in packages)
        + f"\ndevice: {torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu'}\n",
        encoding="utf-8",
    )

    total, warmup = cfg["total_iters"], mcfg["warmup_iters"]
    consumed = iteration * accum
    if exact_epochs:
        full_epochs, within_epoch = divmod(iteration, steps_per_epoch)
        consumed = full_epochs * batches_per_epoch + within_epoch * accum
    batches = training_batches(dataset, hw, cfg["seed"], consumed, device)
    validation = loader_for(cfg, "minival", device)
    if pending_minival is not None:
        save_metrics(cfg, "minival", pending_minival, len(validation.dataset), iteration)
    last_saved = monotonic()
    window_time, window_loss, window_count, window_images = 0.0, 0.0, 0, 0
    architecture = model.config.to_dict()
    first_update = iteration + 10
    print(format_progress("Train", iteration, total, train_seconds,
                          steps_per_epoch=steps_per_epoch, target_epochs=target_epochs), flush=True)
    while total is None or iteration < total:
        model.train()
        warmup_steps = min(warmup, max(1, total // 2)) if total is not None else warmup
        set_lr(optimizer, iteration, warmup_steps, total, lr_schedule, min_lr_ratio)
        start = monotonic()
        # Bước cuối có thể tích lũy ít micro-batch hơn để dừng đúng cuối epoch.
        micro_batches = accum if target_batches is None else min(accum, target_batches - iteration * accum)
        if exact_epochs:
            micro_batches = min(accum, batches_per_epoch - (iteration % steps_per_epoch) * accum)
        batch_group = [next(batches) for _ in range(micro_batches)]
        loss = step(model, optimizer, scaler, batch_group,
                    hw["precision"], device, weights, aux_spec, blv)
        if not math.isfinite(loss):
            raise ValueError(f"Loss không hữu hạn ở iter {iteration + 1}. Kiểm tra mask hoặc precision.")
        if ema_state is not None:
            update_ema(ema_state, model, ema_decay)
        iteration += 1
        elapsed = monotonic() - start
        train_seconds += elapsed
        window_time += elapsed
        window_loss += loss
        window_count += 1
        window_images += sum(len(images) for images, _, _ in batch_group)

        if total is None:
            if iteration > 10:
                cfg["timing_seconds"] += elapsed
            if iteration == 50:
                sec_per_iter = cfg["timing_seconds"] / 40
                budget = hw["time_budget_hours"] * 3600 * 0.85
                estimate = int(budget / sec_per_iter) // 500 * 500
                total = cfg["total_iters"] = min(hw["max_iters"], max(50, estimate))
                write_yaml(out / "config.yaml", cfg)
                print(f"Ngân sách: {sec_per_iter:.3f}s/iter, chốt {total} iter.", flush=True)
                if total < 8000:
                    print("Ngân sách dưới mức 8.000 iter trong pipeline nhóm.", flush=True)

        if exact_epochs:
            due = iteration % steps_per_epoch == 0
        else:
            due = iteration % hw["eval_interval"] == 0
        should_evaluate = total is not None and (due or iteration == total)
        timed_save = monotonic() - last_saved >= 900
        log_step = iteration % 50 == 0 or should_evaluate or timed_save
        if log_step or iteration == first_update:
            speed = window_time / window_count
            status = format_progress("Train", iteration, total, train_seconds, speed,
                                     window_images / window_count, steps_per_epoch=steps_per_epoch,
                                     target_epochs=target_epochs)
            print(f"{status} | loss {window_loss / window_count:.4f}", flush=True)

        miou, improved = None, False
        if should_evaluate:
            print(f"Đang chấm minival ở bước {iteration}...", flush=True)
            eval_start = monotonic()
            matrix = (measure_with_ema(model, ema_state, validation, hw["precision"], device)
                      if ema_state is not None else measure(model, validation, hw["precision"], device))
            miou = summarize(matrix)["miou"]
            print(f"Minival bước {iteration}: {miou:.2%} mIoU | {format_duration(monotonic() - eval_start)}", flush=True)
            if miou > best:
                best, improved = miou, True

        if log_step:
            row = (iteration, window_loss / window_count, optimizer.param_groups[0]["lr"],
                   window_time / window_count, miou)
            with log_path.open("a", newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerow(row)
            window_time, window_loss, window_count, window_images = 0.0, 0.0, 0, 0

            if hw.get("eval_each_epoch"):
                print(f"Lịch sử {iteration}", flush=True)

        if improved or iteration % 1000 == 0 or iteration == total or timed_save:
            payload = {
                "model": model.state_dict(), "architecture": architecture, "config": cfg,
                "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                "iter": iteration, "best_miou": best, "new_best": improved,
                "train_seconds": train_seconds, "train_sha256": signature,
                "best_matrix": torch.from_numpy(matrix) if improved else None,
                "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            }
            if ema_state is not None:
                payload["ema_model"] = {k: v.detach().cpu() for k, v in ema_state.items()}
            atomic_write(last_path, lambda temp: torch.save(payload, temp))
            if improved:
                if ema_state is not None:
                    best_payload = dict(payload)
                    best_payload["model"] = {
                        k: v.detach().cpu().to(dtype=payload["model"][k].dtype)
                        for k, v in ema_state.items()
                    }
                    persist_best(best_path, best_payload)
                else:
                    persist_best(best_path, payload)
                save_metrics(cfg, "minival", matrix, len(validation.dataset), iteration)
            last_saved = monotonic()
            print(f"Đã lưu checkpoint ở bước {iteration}"
                  + (" | best.pt mới" if improved else ""), flush=True)
    batches.close()
    write_json(out / "train_summary.json", {
        "completed_iters": iteration,
        "completed_epochs": target_epochs if target_epochs is not None else iteration / steps_per_epoch,
        "best_minival_miou": best,
        "train_seconds": train_seconds,
    })
    print(f"Hoàn tất {iteration} iter | best minival {best:.2%} | {best_path}")


def persist_best(path, payload):
    fields = ("model", "architecture", "config", "iter", "best_miou")
    atomic_write(path, lambda temp: torch.save({key: payload[key] for key in fields}, temp))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="configs/models/segformer_b0_vanh.yaml")
    parser.add_argument("--hw", default="configs/hw/colab_free.yaml")
    parser.add_argument("--data", default="configs/data_b0.yaml")
    parser.add_argument("--run-name", default="segformer_b0__colab_free__vanh")
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    length = parser.add_mutually_exclusive_group()
    length.add_argument("--epochs", type=int, help="Ghi đè số epoch trong cấu hình GPU")
    length.add_argument("--max-iters", type=int, help="Giữ ngân sách theo số bước cho run cũ hoặc run thử")
    parser.add_argument("--init-from", help="Tên run hoặc file best.pt khởi tạo cho fine-tune giai đoạn 2")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-iters", type=int, default=300)
    args = parser.parse_args()
    if any(value is not None and value < 1 for value in (args.epochs, args.max_iters, args.smoke_iters)):
        parser.error("Số epoch và số bước phải dương.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("Chưa thấy CUDA. Trên Colab hãy chọn runtime GPU.")
    torch.manual_seed(42)
    (smoke if args.smoke else train)(args, torch.device(args.device))


if __name__ == "__main__":
    main()
