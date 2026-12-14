"""BLV (Balancing Logit Variation) tests for the V8 run. CPU only, no dataset needed."""

import math

import numpy as np
from PIL import Image
import pytest
import torch
import torch.nn.functional as F

from src.segformer_b0.constants import IGNORE, NUM_CLASSES
from src.segformer_b0.models import blv_perturb, blv_scale, logits_at, loss_sum, soft_dice_loss
from src.segformer_b0.train import count_class_pixels, resolve_blv, step


def tiny_model():
    from transformers import SegformerConfig, SegformerForSemanticSegmentation

    torch.manual_seed(0)
    config = SegformerConfig(
        num_labels=NUM_CLASSES, depths=[1, 1, 1, 1], hidden_sizes=[8, 16, 32, 64],
        num_attention_heads=[1, 2, 4, 8], decoder_hidden_size=32,
        hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0,
        drop_path_rate=0.0, classifier_dropout_prob=0.0,
    )
    return SegformerForSemanticSegmentation(config)


def batch():
    generator = torch.Generator().manual_seed(1)
    images = torch.randn(2, 3, 64, 64, generator=generator)
    masks = torch.randint(0, NUM_CLASSES, (2, 64, 64), generator=generator)
    masks[:, :8] = IGNORE
    return images, masks, ["a", "b"]


def test_scale_follows_official_formula_and_favors_rare_classes():
    pixels = [1_000_000] + [10_000] * (NUM_CLASSES - 2) + [100]
    scale = blv_scale(pixels)
    total = sum(pixels)
    expected = torch.tensor([math.log(total / q) for q in pixels])
    assert torch.allclose(scale, expected / expected.max())
    assert scale[-1] == 1.0
    assert scale[0] < scale[1] < scale[-1]


def test_scale_stays_finite_when_a_class_has_no_pixels():
    scale = blv_scale([1000] * (NUM_CLASSES - 1) + [0])
    assert torch.isfinite(scale).all()


def test_perturb_adds_non_negative_noise_bounded_by_class_scale():
    torch.manual_seed(0)
    scale = blv_scale([10 ** 9] + [10 ** 5] * (NUM_CLASSES - 2) + [10])
    logits = torch.zeros(1, NUM_CLASSES, 32, 32)
    noise = blv_perturb(logits, scale, sigma=4.0)
    assert noise.shape == logits.shape
    assert (noise >= 0).all()
    assert (noise <= scale[None, :, None, None] + 1e-6).all()
    # Rare classes move more than frequent ones on average.
    assert noise[:, -1].mean() > 10 * noise[:, 0].mean()
    # Original logits are not modified in place.
    assert not logits.any()


def test_loss_sum_without_perturb_matches_plain_cross_entropy():
    model = tiny_model().eval()
    images, masks, _ = batch()
    expected = F.cross_entropy(
        logits_at(model, images, masks.shape[-2:], "fp32"), masks, ignore_index=IGNORE, reduction="sum")
    assert torch.allclose(loss_sum(model, images, masks, "fp32"), expected)


def manual_ce_dice(model, images, masks, perturb=None):
    logits = logits_at(model, images, masks.shape[-2:], "fp32")
    if perturb is not None:
        logits = perturb(logits)
    valid = int(masks.ne(IGNORE).sum())
    ce = F.cross_entropy(logits, masks, ignore_index=IGNORE, reduction="sum") / valid
    return float((0.75 * ce + 0.25 * soft_dice_loss(logits, masks)).detach())


def run_step(blv):
    model = tiny_model().eval()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    return step(model, optimizer, scaler, [batch()], "fp32", torch.device("cpu"),
                None, ("ce_dice", 0.25, {}), blv)


def test_step_without_blv_is_the_v6_loss():
    images, masks, _ = batch()
    assert run_step(None) == pytest.approx(manual_ce_dice(tiny_model().eval(), images, masks), abs=1e-6)


def test_step_with_blv_applies_the_perturbation_to_ce_and_dice():
    images, masks, _ = batch()
    scale = blv_scale(list(range(1, NUM_CLASSES + 1)))
    torch.manual_seed(5)
    actual = run_step((scale, 4.0))
    torch.manual_seed(5)
    expected = manual_ce_dice(tiny_model().eval(), images, masks,
                              lambda logits: blv_perturb(logits, scale, 4.0))
    assert actual == pytest.approx(expected, abs=1e-6)
    assert actual != pytest.approx(run_step(None), abs=1e-4)


def write_mask(path, values):
    Image.fromarray(np.asarray(values, dtype=np.uint8)).save(path)


def test_count_class_pixels_skips_ignore(tmp_path):
    write_mask(tmp_path / "a.png", [[0, 0], [1, IGNORE]])
    write_mask(tmp_path / "b.png", [[18, IGNORE], [IGNORE, 0]])
    samples = [("a", None, tmp_path / "a.png"), ("b", None, tmp_path / "b.png")]
    counts = count_class_pixels(samples, (2, 2))
    assert counts == [3, 1] + [0] * 16 + [1]
    assert all(type(value) is int for value in counts)


def test_resolve_blv_is_off_by_default():
    cfg = {"model": {"loss": "ce_dice"}, "data": {}}
    assert resolve_blv(cfg, [], torch.device("cpu")) is None
    assert "blv_class_pixels" not in cfg


def test_resolve_blv_stores_counts_and_reuses_them_on_resume(tmp_path):
    write_mask(tmp_path / "a.png", [[0, 0], [0, 1]])
    cfg = {"model": {"blv": {"enabled": True, "sigma": 4}}, "data": {"orig_size": [2, 2]}}
    scale, sigma = resolve_blv(cfg, [("a", None, tmp_path / "a.png")], torch.device("cpu"))
    assert sigma == 4.0
    assert cfg["blv_class_pixels"] == [3, 1] + [0] * 17
    # A resumed run keeps the counts in the checkpoint config and never rereads masks.
    again, _ = resolve_blv(cfg, [("gone", None, tmp_path / "gone.png")], torch.device("cpu"))
    assert torch.equal(scale, again)


@pytest.mark.parametrize("stage,baseline", [
    ("stage1", "segformer_b0_v5_stage1"),
    ("stage2", "segformer_b0_v6_stage2_dice"),
])
def test_v8_configs_differ_from_v6_only_by_blv(stage, baseline):
    from src.segformer_b0.utils import load_yaml

    v8 = load_yaml(f"configs/models/segformer_b0_v8_blv_{stage}.yaml")
    assert v8.pop("blv") == {"enabled": True, "sigma": 4}
    assert v8 == load_yaml(f"configs/models/{baseline}.yaml")
