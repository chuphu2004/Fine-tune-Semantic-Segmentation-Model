"""Model segmentation chung cho train, đánh giá và pre-label."""

from contextlib import nullcontext

import torch
import torch.nn.functional as F

from .constants import CLASS_NAMES, IGNORE, NUM_CLASSES


def build_model(cfg, snapshot=None):
    from transformers import SegformerConfig, SegformerForSemanticSegmentation

    if cfg["arch"] != "segformer":
        raise ValueError(f"Kiến trúc chưa được hỗ trợ: {cfg['arch']}")
    if snapshot is None:
        model = SegformerForSemanticSegmentation.from_pretrained(cfg["hf_id"])
    else:
        # Khôi phục offline từ checkpoint fine-tune, kể cả cấu trúc head.
        model = SegformerForSemanticSegmentation(SegformerConfig.from_dict(snapshot["architecture"]))
        model.load_state_dict(snapshot["model"])
    labels = tuple(model.config.id2label[i] for i in range(NUM_CLASSES))
    if model.config.num_labels != NUM_CLASSES or labels != CLASS_NAMES:
        raise ValueError("Head của checkpoint phải có đúng 19 lớp theo thứ tự trainId.")
    return model


def precision_context(device, precision):
    if device.type == "cpu" or precision == "fp32":
        return nullcontext()
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[precision]
    return torch.autocast(device_type=device.type, dtype=dtype)


def logits_at(model, images, size, precision, flip=False):
    with precision_context(images.device, precision):
        logits = model(pixel_values=images).logits
        if flip:
            mirrored = model(pixel_values=images.flip(-1)).logits.flip(-1)
            logits = (logits.softmax(1) + mirrored.softmax(1)) / 2
    # Nội suy logits trước argmax để giữ cùng giao thức với baseline nhóm.
    return F.interpolate(logits.float(), size=size, mode="bilinear", align_corners=False)


def probs_multiscale(model, images, size, precision, scales, flip=False):
    """Trung bình xác suất softmax qua nhiều tỉ lệ ảnh (và lật ngang) ở độ phân giải đích."""
    height, width = images.shape[-2:]
    total, count = None, 0
    for scale in scales:
        if scale == 1.0:
            scaled = images
        else:
            target = (max(32, round(height * scale)), max(32, round(width * scale)))
            scaled = F.interpolate(images, size=target, mode="bilinear", align_corners=False)
        views = [(scaled, False), (scaled.flip(-1), True)] if flip else [(scaled, False)]
        for view, mirrored in views:
            with precision_context(images.device, precision):
                logits = model(pixel_values=view).logits
            if mirrored:
                logits = logits.flip(-1)
            probs = F.interpolate(logits.float(), size=size, mode="bilinear", align_corners=False).softmax(1)
            total = probs if total is None else total + probs
            count += 1
    return total / count


def soft_dice_loss(logits, masks, smooth=1.0):
    """Multi-class soft Dice loss chỉ tính trên các lớp có mặt trong batch để không đè âm lớp hiếm."""
    valid = masks != IGNORE
    if not valid.any():
        return logits.sum() * 0.0
    probs = logits.softmax(dim=1).permute(0, 2, 3, 1)[valid]
    targets = F.one_hot(masks[valid], NUM_CLASSES).float()
    gt_sum = targets.sum(dim=0)
    present = gt_sum > 0
    if not present.any():
        return logits.sum() * 0.0
    inter = (probs[:, present] * targets[:, present]).sum(dim=0)
    denom = probs[:, present].sum(dim=0) + gt_sum[present]
    dice = (2.0 * inter + smooth) / (denom + smooth)
    return (1.0 - dice).mean()


def _lovasz_grad(gt_sorted):
    """Gradient của Lovász extension cho Jaccard loss (Berman et al., CVPR 2018)."""
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.float().cumsum(0)
    union = gts + (1 - gt_sorted).float().cumsum(0)
    jaccard = 1.0 - intersection / union
    if gt_sorted.numel() > 1:
        jaccard[1:] = jaccard[1:] - jaccard[:-1]
    return jaccard


def lovasz_softmax_loss(logits, masks):
    """Multi-class Lovász-Softmax chỉ tính trên các lớp có mặt trong batch để tối ưu trực tiếp mIoU."""
    valid = masks != IGNORE
    if not valid.any():
        return logits.sum() * 0.0
    probs = logits.float().softmax(dim=1).permute(0, 2, 3, 1)[valid]
    labels = masks[valid]
    losses = []
    for cid in range(NUM_CLASSES):
        fg = (labels == cid).float()
        if fg.sum() == 0:
            continue
        errors = (fg - probs[:, cid]).abs()
        errors_sorted, perm = torch.sort(errors, 0, descending=True)
        fg_sorted = fg[perm]
        losses.append(torch.dot(errors_sorted, _lovasz_grad(fg_sorted)))
    if not losses:
        return logits.sum() * 0.0
    return torch.stack(losses).mean()


def blv_scale(class_pixels):
    """Per-class noise scale of Balancing Logit Variation (Wang et al., CVPR 2023)."""
    # A class without pixels counts as one pixel so the log stays finite.
    counts = torch.tensor(class_pixels, dtype=torch.float64).clamp_min(1)
    spread = counts.sum().log() - counts.log()
    return (spread / spread.max()).float()


def blv_perturb(logits, scale, sigma):
    """Add the BLV training noise: |clamp(N(0, sigma), -1, 1)| * class scale, as in grantword8/BLV."""
    noise = torch.empty_like(logits).normal_(0.0, sigma).clamp_(-1.0, 1.0).abs_()
    return logits + noise * scale.to(logits.device).view(1, -1, 1, 1)


def loss_sum(model, images, masks, precision, class_weights=None, *, return_logits=False, perturb=None):
    logits = logits_at(model, images, masks.shape[-2:], precision)
    if perturb is not None:
        logits = perturb(logits)
    ce = F.cross_entropy(logits, masks, weight=class_weights, ignore_index=IGNORE, reduction="sum")
    return (ce, logits) if return_logits else ce


def ohem_ce_loss(logits, masks, thresh=0.7, min_kept=100000):
    """Online Hard Example Mining CE: dồn gradient vào các pixel khó (prob < thresh), giữ tối thiểu min_kept pixel."""
    valid = masks != IGNORE
    n_valid = int(valid.sum())
    if n_valid == 0:
        return logits.sum() * 0.0
    per_pixel = F.cross_entropy(logits, masks, ignore_index=IGNORE, reduction="none")[valid]
    min_k = min(int(min_kept), n_valid)
    threshold = float(-torch.log(torch.tensor(max(1e-6, min(float(thresh), 1.0 - 1e-6)))))
    sorted_loss, _ = torch.sort(per_pixel, descending=True)
    if sorted_loss[min_k - 1] > threshold:
        hard = sorted_loss[sorted_loss > threshold]
    else:
        hard = sorted_loss[:min_k]
    return hard.mean()
