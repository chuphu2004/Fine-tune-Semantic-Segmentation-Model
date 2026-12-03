"""Self-checks for metrics, transforms, LR schedule and config overrides. Run: python tests/test_core.py"""
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.metrics import confusion, summarize  # noqa: E402
from src.train import budget_iters, lr_factor  # noqa: E402
from src.transforms import EvalTransform, TrainTransform  # noqa: E402
from src.utils import apply_overrides  # noqa: E402


def test_metrics():
    gt = torch.tensor([0, 0, 1, 1, 255, 2])
    pred = torch.tensor([0, 1, 1, 1, 0, 0])
    c = confusion(pred, gt, n=19)
    assert c.sum() == 5  # the 255 pixel is ignored
    m = summarize(c.numpy())
    # road: tp1 fp1(class2->0) fn1 -> 1/3; sidewalk: tp2 fp1 -> 2/3; building: tp0 fn1 -> 0; others NaN
    assert abs(m["per_class"]["road"] - 1 / 3) < 1e-9 and abs(m["per_class"]["sidewalk"] - 2 / 3) < 1e-9
    assert m["per_class"]["building"] == 0 and m["per_class"]["sky"] is None and len(m["nan_classes"]) == 16
    assert abs(m["miou"] - 1 / 3) < 1e-9 and abs(m["pixel_acc"] - 3 / 5) < 1e-9


def test_train_transform():
    random.seed(0)
    torch.manual_seed(0)
    img = torch.randint(0, 256, (3, 720, 1280), dtype=torch.uint8)
    mask = torch.randint(0, 19, (720, 1280), dtype=torch.uint8)
    mask[:100] = 255
    tf = TrainTransform(512, (512, 1024), [0.5] * 3, [0.5] * 3)
    for _ in range(20):
        x, y = tf(img, mask)
        assert x.shape == (3, 512, 1024) and x.dtype == torch.float32 and y.shape == (512, 1024)
        assert y.dtype == torch.long and set(y.unique().tolist()) <= set(range(19)) | {255}  # nearest: no new ids
    # padding: a tiny scale forces pad -> mask pad must be 255, image pad 0 (-> -1 after (0-0.5)/0.5)
    tf.scale = (0.5, 0.5)
    x, y = tf(img, torch.zeros_like(mask))
    assert (y[:, -50:] == 255).all() and torch.allclose(x[:, :, -50:], torch.tensor(-1.0))


def test_eval_transform():
    img = torch.randint(0, 256, (3, 720, 1280), dtype=torch.uint8)
    mask = torch.randint(0, 19, (720, 1280), dtype=torch.uint8)
    x, y = EvalTransform(512, [0.5] * 3, [0.5] * 3)(img, mask)
    assert x.shape == (3, 512, 910) and y.shape == (720, 1280) and torch.equal(y, mask.long())


def test_schedule_and_budget():
    assert lr_factor(0, 1500, 20000) == 1 / 1500 and lr_factor(1499, 1500, 20000) == 1.0
    assert lr_factor(1500, 1500, 20000) == 1.0 and lr_factor(20000, 1500, 20000) == 0.0
    assert abs(lr_factor(10750, 1500, 20000) - 0.5) < 1e-9
    hw = {"time_budget_hours": 10, "max_iters": 20000}
    assert budget_iters(hw, 1.0) == 20000  # capped by max_iters
    assert budget_iters(hw, 3.0) == 10000  # 10h*3600*0.85/3 = 10200 -> 10000 (multiple of 500)


def test_ensemble():
    from src.ensemble import renorm_without, score, simplex_grid
    assert len(simplex_grid(2)) == 11 and len(simplex_grid(3)) == 66 and len(simplex_grid(4)) == 286
    assert all(abs(sum(w) - 1) < 1e-9 for w in simplex_grid(4))
    assert np.allclose(renorm_without([0.2, 0.3, 0.5], 0), [0.0, 0.375, 0.625])
    assert renorm_without([1.0, 0.0], 0) == [0.0, 1.0]  # all remaining weight 0 -> equal over the rest
    if not torch.cuda.is_available():
        return
    gt = torch.randint(0, 19, (1, 8, 8))

    class Fake(torch.nn.Module):  # logits peaked on a fixed label map
        SCORES = False

        def __init__(self, labels):
            super().__init__()
            self.labels = labels

        def predict_logits(self, x):
            return torch.nn.functional.one_hot(self.labels, 19).permute(0, 3, 1, 2).float().cuda() * 10

    members = [({"hw": {"precision": "fp32"}}, Fake(gt)), ({"hw": {"precision": "fp32"}}, Fake((gt + 1) % 19))]
    loader = [((torch.zeros(1, 3, 8, 8), torch.zeros(1, 3, 8, 8)), gt, ("stem",))]  # = BDDSegDataset batch
    c_good, c_bad, c_mix = score(members, loader, [[1.0, 0.0], [0.0, 1.0], [0.7, 0.3]])
    assert summarize(c_good)["pixel_acc"] == 1 and summarize(c_bad)["pixel_acc"] == 0
    assert summarize(c_mix)["pixel_acc"] == 1


def test_overrides():
    cfg = apply_overrides({"hw": {"batch_size": 4, "crop_size": [1, 2]}}, ["hw.batch_size=2", "hw.crop_size=[3,4]"])
    assert cfg["hw"] == {"batch_size": 2, "crop_size": [3, 4]}
    try:
        apply_overrides(cfg, ["hw.bach_size=2"])
        raise RuntimeError("typo must fail")
    except AssertionError:
        pass


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
