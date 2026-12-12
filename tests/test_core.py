"""Self-checks for metrics, transforms, LR schedule and config overrides. Run: python tests/test_core.py"""
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.metrics import ap_hist, average_precision, confusion, summarize  # noqa: E402
from src.train import budget_iters, epoch_pos, lr_factor  # noqa: E402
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


def test_predict_scales():
    from src.evaluate import n_views, predict
    torch.manual_seed(0)
    conv = torch.nn.Conv2d(3, 19, 1)

    class Fake(torch.nn.Module):  # 1/4-resolution logits like SegFormer
        def predict_logits(self, x):
            return conv(torch.nn.functional.avg_pool2d(x, 4))

    m, x, size = Fake(), torch.randn(2, 3, 32, 48), (40, 60)
    up = lambda o: torch.nn.functional.interpolate(o, size=size, mode="bilinear", align_corners=False)
    assert torch.equal(predict(m, x, size, "fp32"), up(m.predict_logits(x)))  # default = old behaviour
    old_tta = up(m.predict_logits(x).softmax(1) + m.predict_logits(x.flip(-1)).flip(-1).softmax(1))
    assert torch.equal(predict(m, x, size, "fp32", tta=True), old_tta)
    out = predict(m, x, size, "fp32", tta=True, scales=(0.5, 1.0, 1.5))
    assert out.shape == (2, 19, 40, 60) and n_views(True, (0.5, 1.0, 1.5)) == 6
    assert torch.allclose(out.sum(1), torch.full((2, 40, 60), 6.0))  # sum of 6 softmaxes


def test_average_precision():
    g = torch.Generator().manual_seed(0)
    gt = torch.randint(0, 3, (2, 16, 16), generator=g)
    gt[0, :2] = 255
    # scores on bin centres -> histogram AP must equal the exact tie-aware AP
    prob = (torch.randint(0, 10, (2, 3, 16, 16), generator=g).float() + 0.5) / 10
    ap = average_precision(ap_hist(prob, gt, n=3, bins=10).numpy())
    keep = gt != 255
    for c in range(3):
        s, y = prob[:, c][keep].numpy(), (gt[keep] == c).numpy()
        ts = np.unique(s)[::-1]
        tp = np.array([y[s >= t].sum() for t in ts])
        fp = np.array([(~y)[s >= t].sum() for t in ts])
        exact = (np.diff(tp, prepend=0) * tp / (tp + fp)).sum() / y.sum()
        assert abs(ap[c] - exact) < 1e-9, (c, ap[c], exact)
    perfect = torch.nn.functional.one_hot(gt.clamp(max=2), 3).permute(0, 3, 1, 2).float()
    assert np.allclose(average_precision(ap_hist(perfect, gt, n=3).numpy()), 1)
    assert np.isnan(average_precision(ap_hist(prob, torch.zeros_like(gt), n=3).numpy())[1])  # class 1 absent


def test_epoch_pos():
    from fractions import Fraction
    for batches, accum, total in ((1625, 2, 20000), (1625, 3, 5000), (7, 1, 30)):
        ipe = Fraction(batches, accum)
        prev, ends = (0, 0, 0), []
        for it in range(1, total + 1):
            e, k, n = epoch_pos(it, ipe, total)
            assert 1 <= k <= n and (k == prev[1] + 1 if e == prev[0] else (k == 1 and e == prev[0] + 1))
            if k == n:
                ends.append(it)
            prev = (e, k, n)
        assert ends[-1] == total and len(ends) == math.ceil(total / ipe)
    assert epoch_pos(812, Fraction(1625, 2), 20000) == (1, 812, 812)
    assert epoch_pos(813, Fraction(1625, 2), 20000) == (2, 1, 813)
    assert epoch_pos(20000, Fraction(1625, 2), 20000) == (25, 500, 500)


def test_ohem():
    from src.models import ohem_ce
    gt = torch.tensor([[[0, 1, 2, 0], [1, 255, 2, 255]]])
    a = torch.tensor([[[3.0, 2, 0, -1], [1, -5, 0.5, -5]]])  # GT-class logit, others 0; ignored pixels look hardest
    logits = torch.zeros(1, 3, 2, 4).scatter_(1, gt.clamp(max=2)[:, None], a[:, None])
    p = (a.exp() / (a.exp() + 2)).flatten()  # GT-class softmax prob: .909 .787 .333 .155 | .576 ign .452 ign
    for thresh, min_kept, kept in ((0.7, 2, [2, 3, 4, 6]),  # confident .909 / .787 dropped
                                   (0.3, 5, [1, 2, 3, 4, 6]),  # thresh alone keeps 1 pixel; min_kept forces 5 hardest
                                   (0.7, 6, [0, 1, 2, 3, 4, 6]), (0.7, 10 ** 5, [0, 1, 2, 3, 4, 6])):  # <= min_kept valid
        x = logits.clone().requires_grad_()
        loss = ohem_ce(x, gt, thresh, min_kept)
        assert abs(loss.item() + p[kept].log().mean().item()) < 1e-6, (thresh, min_kept, loss.item())
        loss.backward()
        assert [i for i in range(8) if x.grad.flatten(2)[0, :, i].any()] == kept  # only kept pixels get gradient
    w = torch.tensor([1.0, 2.0, 4.0])  # kept [2, 3, 4, 6] have GT classes 2, 0, 1, 2
    expect = -(p[[2, 3, 4, 6]].log() * torch.tensor([4.0, 1, 2, 4])).sum() / 11
    assert abs(ohem_ce(logits, gt, 0.7, 2, weight=w).item() - expect.item()) < 1e-6
    assert abs(ohem_ce(logits, gt, 0.7, 2, weight=torch.ones(3)).item() - ohem_ce(logits, gt, 0.7, 2).item()) < 1e-6
    from src.models import SegModel
    assert SegModel({"loss": "ohem"}).class_weight is None
    sq = SegModel({"loss": "ohem", "class_weight_power": 0.5}).class_weight
    assert abs((sq.max() / sq.min()).item() ** 2 - (SegModel({"loss": "ce_weighted"}).class_weight.max()
                                                    / SegModel({"loss": "ce_weighted"}).class_weight.min()).item()) < 1e-3


def test_overrides():
    cfg = apply_overrides({"hw": {"batch_size": 4, "crop_size": [1, 2]}}, ["hw.batch_size=2", "hw.crop_size=[3,4]"])
    assert cfg["hw"] == {"batch_size": 2, "crop_size": [3, 4]}
    try:
        apply_overrides(cfg, ["hw.bach_size=2"])
        raise RuntimeError("typo must fail")
    except AssertionError:
        pass


def test_extra_train():
    import tempfile
    from PIL import Image
    from src.datasets import make_dataset
    tmp = Path(tempfile.mkdtemp())
    for stem in ("a", "b"):
        (tmp / "images").mkdir(parents=True, exist_ok=True), (tmp / "label").mkdir(exist_ok=True)
        Image.new("RGB", (8, 4)).save(tmp / "images" / f"{stem}.jpg")
        Image.new("L", (8, 4), 7).save(tmp / "label" / f"{stem}_train_id.png")
    cfg = {"data_root": "bdd100k_seg/bdd100k/seg", "img_dir": "images", "mask_dir": "labels", "splits_dir": "splits",
           "mask_suffix": "_train_id.png", "extra_train": [str(tmp)]}
    ds = make_dataset(cfg, "train", lambda i, m: (i, m))
    n_bdd = len(Path("splits/train.txt").read_text().split()) if Path("splits/train.txt").exists() else 6500
    assert len(ds) == n_bdd + 2
    img, mask, stem = ds[len(ds) - 1]
    assert stem == "b" and img.shape == (3, 4, 8) and int(mask.max()) == 7
    (tmp / "ids.txt").write_text("b" + chr(10))
    cfg["extra_train"] = [str(tmp), {"dir": str(tmp), "ids": str(tmp / "ids.txt")}]  # whole folder + a subset
    assert len(make_dataset(cfg, "train", lambda i, m: (i, m))) == n_bdd + 3


def test_queue_params():
    import nbformat
    from scripts.extra_splits import group
    from scripts.run_queue import NOTEBOOK, run_name, set_params
    nb = set_params(nbformat.read(NOTEBOOK, as_version=4), {"OWNER": "X1", "OVERRIDES": ["data.extra_train=[a]"]})
    assert run_name(nb)[0].endswith("__X1") and "OVERRIDES = ['data.extra_train=[a]']" in nb.cells[2].source
    assert group("acdc_night_GOPR0376_frame_000001") == group("acdc_night_GP010376_frame_000009") == "acdc:0376"
    assert group("nightcity_Tokyo_0001") == group("enrich_nightcity_val_tokyo_3") and group("m33_p02_090") is None


def test_synth_night():
    from scripts.synth_night import foot_scale, paste, split_ids
    ids = [f"id{i}" for i in range(50)]
    a, b = split_ids(ids)
    assert not set(a) & set(b) and sorted(a + b) == sorted(ids) and split_ids(ids) == (a, b) and a and b
    assert foot_scale(524, 424, 324) == 2.0
    img, mask = np.zeros((10, 12, 3), np.uint8), np.full((10, 12), 2, np.uint8)
    rgb = np.full((3, 2, 3), 7, np.uint8)
    cls = np.array([[12, 12], [17, 17], [17, 0]], np.uint8)
    sel = np.array([[1, 1], [1, 1], [1, 0]], bool)
    i2, m2 = paste(img, mask, rgb, cls, sel, top=4, left=5)
    assert (m2[4:7, 5:7][sel] == cls[sel]).all() and m2[6, 6] == 2  # unselected pixel of the crop untouched
    assert (m2 != mask).sum() == 5 and (i2 != img).any(2).sum() == 5 and (mask == 2).all()  # input not mutated
    from scripts.synth_night import darken_black_sky
    sky = np.zeros((40, 40), np.uint8); sky[:20] = 10
    d = darken_black_sky(np.full((40, 40, 3), 255, np.uint8), sky)
    assert d[0, 0].tolist() == [12, 11, 10] and d[-1, -1].tolist() == [153, 140, 125]  # sky black, rest x0.6 warm


def test_synth_t2i_chunks():
    from scripts.synth_t2i import chunk_ids
    rows = chunk_ids(list(range(100, 180)), 1, 2, 0, 3)  # 80 tokens -> 75 + 5, plus one empty row
    assert [len(r) for r in rows] == [77, 77, 77] and rows[0][:2] == [1, 100] and rows[0][76] == 2
    assert rows[1][:7] == [1, 175, 176, 177, 178, 179, 2] and rows[1][7:] == [0] * 70 and rows[2][:3] == [1, 2, 0]
    from scripts.synth_t2i import compose, objects
    m = np.zeros((4, 40, 40), bool)
    m[0, 5:15, 5:10] = True    # person
    m[1, 12:20, 4:12] = True   # bicycle touching the person -> person becomes rider
    m[2, 25:35, 20:35] = True  # car
    m[3, 25:35, 21:35] = True  # same car again, lower score -> dropped
    objs = objects(["person", "bicycle", "car", "car"], [0.9, 0.8, 0.7, 0.6], m)
    assert sorted(c for c, _, _ in objs) == [12, 13, 18]
    pred = np.full((40, 40), 10, np.int64)  # sky
    pred[2:5, 30:33] = 2   # 3x3 building speckle -> voted away
    pred[:10, :10] = 11    # B2 person that SAM 3 did not find -> 255
    lab = compose(pred, objs)
    assert lab[0, 0] == 255 and lab[3, 31] == 10 and lab[30, 30] == 13 and lab[12, 7] == 12  # rider over bicycle
    import time
    from scripts.synth_t2i import deadline
    eve = time.mktime((2026, 12, 8, 23, 0, 0, 0, 0, -1))
    assert deadline("07:00", eve) - eve == 8 * 3600 and deadline("23:30", eve) - eve == 1800 and deadline(None) is None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
