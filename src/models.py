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


def loss_sum(model, images, masks, precision, class_weights=None):
    logits = logits_at(model, images, masks.shape[-2:], precision)
    return F.cross_entropy(logits, masks, weight=class_weights, ignore_index=IGNORE, reduction="sum")
