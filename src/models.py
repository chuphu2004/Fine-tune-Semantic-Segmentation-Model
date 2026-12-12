"""Unified model interface (pipeline.md §5). Teammates add their family to REGISTRY + configs/models/<key>.yaml."""
import json

import torch
import torch.nn as nn
import torch.nn.functional as F

from .constants import CLASS_NAMES, IGNORE, NUM_CLASSES
from .utils import ROOT


def ohem_ce(logits, masks, thresh, min_kept, weight=None):
    """OHEM as mmseg OHEMPixelSampler, over the whole batch: mean CE of the valid pixels whose GT-class softmax prob
    is <= max(thresh, min_kept-th smallest prob); all valid pixels when there are <= min_kept of them.
    `weight` [19]: class-weighted mean over the kept pixels (selection stays unweighted)."""
    valid = masks != IGNORE
    pixel = F.cross_entropy(logits, masks, ignore_index=IGNORE, reduction="none")[valid]
    with torch.no_grad():
        prob = torch.exp(-pixel)  # = softmax prob of the GT class
        keep = torch.ones_like(prob, dtype=torch.bool)
        if prob.numel() > min_kept:
            keep = prob <= prob.kthvalue(min_kept).values.clamp(min=thresh)
    if weight is None:
        return pixel[keep].mean()
    w = weight[masks[valid][keep]]
    return (pixel[keep] * w).sum() / w.sum()


class SegModel(nn.Module):
    """compute_loss(images [B,3,H,W] normalized, masks [B,H,W] long) -> scalar.
    predict_logits(images) -> [B,19,h,w] (any h,w; caller upsamples bilinear to 720x1280)."""

    SCORES = False  # True if predict_logits returns non-negative scores, not logits (Mask2Former): ensemble.py

    def __init__(self, model_cfg):
        super().__init__()
        loss = model_cfg.get("loss", "ce")
        assert loss in ("ce", "ce_weighted", "ohem"), f"loss '{loss}' not implemented (ce | ce_weighted | ohem)"
        # class weights from scripts/class_stats.py (data.md §6) ** power: ce_weighted = power 1;
        # class_weight_power (e.g. 0.5 = sqrt, milder) also weights ce / ohem
        power = 1.0 if loss == "ce_weighted" else model_cfg.get("class_weight_power", 0)
        weight = None
        if power:
            w = json.loads((ROOT / "results/data_stats/class_weights.json").read_text(encoding="utf-8"))
            weight = torch.tensor([w[n] for n in CLASS_NAMES], dtype=torch.float32) ** power
        self.register_buffer("class_weight", weight, persistent=False)  # follows .cuda(), not saved in ckpt
        self.ohem = (model_cfg.get("ohem_thresh", 0.7), model_cfg.get("ohem_min_kept", 100000)) if loss == "ohem" \
            else None

    def predict_logits(self, images):
        raise NotImplementedError

    def compute_loss(self, images, masks):
        logits = F.interpolate(self.predict_logits(images), size=masks.shape[-2:], mode="bilinear",
                               align_corners=False)
        if self.ohem:
            return ohem_ce(logits.float(), masks, *self.ohem, weight=self.class_weight)
        return F.cross_entropy(logits.float(), masks, weight=self.class_weight, ignore_index=IGNORE)

    def backbone_and_head(self):
        """(backbone params, head params) for per-group learning rates."""
        raise NotImplementedError


class SegFormer(SegModel):
    def __init__(self, model_cfg):
        super().__init__(model_cfg)
        from transformers import SegformerForSemanticSegmentation
        self.net = SegformerForSemanticSegmentation.from_pretrained(model_cfg["hf_id"], num_labels=NUM_CLASSES)
        # Cityscapes checkpoints keep their head: class order must equal ours, else zero-shot is garbage
        names = [self.net.config.id2label[i] for i in range(NUM_CLASSES)]
        assert names == list(CLASS_NAMES), f"class order mismatch: {names}"

    def predict_logits(self, images):
        return self.net(pixel_values=images).logits  # 1/4 resolution

    def backbone_and_head(self):
        return list(self.net.segformer.parameters()), list(self.net.decode_head.parameters())


REGISTRY = {"segformer": SegFormer}


def build_model(model_cfg):
    return REGISTRY[model_cfg["arch"]](model_cfg)


def param_groups(model, model_cfg):
    backbone, head = model.backbone_and_head()
    assert len(backbone) + len(head) == len([p for p in model.parameters()]), "params missing from groups"
    lr = model_cfg["lr"]
    return [{"params": backbone, "lr": lr * model_cfg.get("backbone_lr_mult", 1.0)},
            {"params": head, "lr": lr * model_cfg.get("head_lr_mult", 1.0)}]
