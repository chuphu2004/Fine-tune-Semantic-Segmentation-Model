"""Ensemble (pipeline.md §8): average class probabilities of several runs online (no probability maps on disk).

python -m src.ensemble --runs <run1> <run2> ... --tune-on minival --report-on test [bonus_test] [--name team]
                       [--ckpt-root checkpoints]

Weights: `equal`, and `tuned` on the first --tune-images minival images at --tune-res (simplex grid step 0.1 for
<= 4 models, coordinate ascent otherwise). Report: equal, tuned and leave-one-out (tuned weights minus one model,
renormalized), all at native 720x1280. Output: results/ensemble__<name>/ in the §10 format + members.json.
"""
import argparse
import copy
import itertools
import json

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .constants import NUM_CLASSES
from .datasets import make_dataset
from .evaluate import load_run, predict, save_metrics
from .metrics import confusion, summarize
from .transforms import build_transforms
from .utils import dump_yaml, run_dir, write_env
from .visualize import save_pred


class MultiInput:
    """Each member gets its own eval transform (mean/std/eval_short); the GT mask stays native."""

    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, img, mask):
        return tuple(tf(img, mask)[0] for tf in self.transforms), mask.long()


def simplex_grid(k, steps=10):
    return [tuple(c / steps for c in combo) for combo in itertools.product(range(steps + 1), repeat=k)
            if sum(combo) == steps]


def renorm_without(w, drop):
    rest = [0.0 if i == drop else v for i, v in enumerate(w)]
    s = sum(rest)
    n = len(w) - 1
    return [v / s for v in rest] if s > 0 else [0.0 if i == drop else 1 / n for i in range(len(w))]


@torch.no_grad()
def member_probs(members, inputs, size):
    """[K,B,19,H,W] probabilities at `size`: logits -> softmax; score models (Mask2Former) -> score / sum."""
    out = []
    for (cfg, model), x in zip(members, inputs):
        s = predict(model, x.cuda(non_blocking=True), size, cfg["hw"]["precision"])
        out.append(s / s.sum(1, keepdim=True).clamp_min(1e-6) if model.SCORES else s.softmax(1))
    return torch.stack(out)


@torch.no_grad()
def score(members, loader, candidates, out_size=None):
    """One pass over loader -> one confusion matrix per candidate weight vector."""
    W = torch.tensor(candidates, dtype=torch.float32, device="cuda")
    confs = torch.zeros(len(candidates), NUM_CLASSES, NUM_CLASSES, dtype=torch.long, device="cuda")
    for inputs, mask, _ in loader:
        mask = mask.cuda(non_blocking=True)
        if out_size:  # cheap tuning resolution; GT downsampled with nearest
            mask = F.interpolate(mask[:, None].float(), size=out_size, mode="nearest")[:, 0].long()
        probs = member_probs(members, inputs, mask.shape[-2:])
        for c0 in range(0, len(candidates), 8):
            preds = torch.einsum("ck,kbjhw->cbjhw", W[c0:c0 + 8], probs).argmax(2)
            for i, p in enumerate(preds):
                confs[c0 + i] += confusion(p, mask)
    return confs.cpu().numpy()


def tune(members, loader, out_size):
    """-> (weights, tune mIoU, method)."""
    k = len(members)
    best_of = lambda cands: max(zip((summarize(c)["miou"] for c in score(members, loader, cands, out_size)),
                                    range(len(cands))))
    if k <= 4:
        cands = simplex_grid(k)
        miou, i = best_of(cands)
        return list(cands[i]), miou, f"grid simplex step 0.1 ({len(cands)} candidates)"
    w, miou = [1 / k] * k, None
    for _ in range(2):
        for j in range(k):
            rest = sum(w) - w[j]
            cands = [[v / 10 if i == j else (wi * (1 - v / 10) / rest if rest > 0 else (1 - v / 10) / (k - 1))
                      for i, wi in enumerate(w)] for v in range(11)]
            miou, i = best_of(cands)
            w = cands[i]
    return w, miou, "coordinate ascent step 0.1, 2 rounds"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--tune-on", default="minival", choices=["minival"])
    ap.add_argument("--report-on", nargs="+", default=["test"], choices=["test", "bonus_test"])
    ap.add_argument("--name", default="team")
    ap.add_argument("--ckpt-root", help="where <run>/best.pt live (default: each run's own hw.ckpt_root)")
    ap.add_argument("--tune-images", type=int, default=200)
    ap.add_argument("--tune-res", type=int, nargs=2, default=[360, 640])
    a = ap.parse_args(argv)
    assert len(a.runs) >= 2, "need at least 2 runs"
    members = [load_run(r, a.ckpt_root)[:2] for r in a.runs]
    k, data_cfg = len(members), members[0][0]["data"]
    nw = members[0][0]["hw"]["num_workers"]
    tf = MultiInput([build_transforms(cfg)[1] for cfg, _ in members])

    def loader(split, n=None):
        ds = make_dataset(data_cfg, split, tf)
        ds.ids = ds.ids[:n] if n else ds.ids
        return DataLoader(ds, batch_size=1, num_workers=nw, pin_memory=True)

    equal = [1 / k] * k
    tuned, tune_miou, method = tune(members, loader(a.tune_on, a.tune_images), tuple(a.tune_res))
    print(f"tuned weights {[round(w, 2) for w in tuned]} ({method}): {a.tune_on}[:{a.tune_images}] "
          f"@{a.tune_res} mIoU {tune_miou:.4f}", flush=True)

    name = f"ensemble__{a.name}"
    out = run_dir(name)
    cfg = copy.deepcopy(members[0][0])  # data/hw/eval settings for visualize; members keep their own
    cfg.pop("pretrained_only", None)
    cfg.update(run_name=name, model_key="ensemble", train={"total_iters": 0, "sec_per_iter": None},
               model={"arch": "ensemble", "init": "+".join(sorted({c["model"].get("init", "?") for c, _ in members}))},
               ensemble={"runs": a.runs, "weights_equal": equal, "weights_tuned": tuned})
    dump_yaml(cfg, out / "config.yaml")
    write_env(out / "env.txt")
    info = {"members": {"runs": a.runs, "weights_equal": equal, "weights_tuned": tuned,
                        "tune": {"split": a.tune_on, "images": a.tune_images, "res": a.tune_res, "method": method,
                                 "miou": tune_miou}}}

    extra = lambda n, w: dict(n_images=n, eval_res=data_cfg["orig_size"], tta=False, ckpt="ensemble", iter=0,
                              weights=w)
    lv = loader(a.tune_on)
    c_eq, c_tu = score(members, lv, [equal, tuned])
    save_metrics(out, f"{a.tune_on}_equal", c_eq, **extra(len(lv.dataset), equal))
    m_val = save_metrics(out, a.tune_on, c_tu, **extra(len(lv.dataset), tuned))

    loo = [renorm_without(tuned, i) for i in range(k)]
    report = []
    for split in a.report_on:
        lt = loader(split)
        confs = score(members, lt, [equal, tuned] + loo)
        m_eq = save_metrics(out, f"{split}_equal", confs[0], **extra(len(lt.dataset), equal))
        m_tu = save_metrics(out, split, confs[1], **extra(len(lt.dataset), tuned))
        info["leave_one_out_" + split] = {r: {"weights": w, "miou": summarize(c)["miou"]}
                                          for r, w, c in zip(a.runs, loo, confs[2:])}
        report.append((split, m_eq["miou"], m_tu["miou"]))
    (out / "members.json").write_text(json.dumps(info, indent=1), encoding="utf-8")

    pred_dir = out / "vis" / "preds"  # tuned predictions for `visualize --compare`
    pred_dir.mkdir(parents=True, exist_ok=True)
    w = torch.tensor(tuned, device="cuda")
    for inputs, mask, (stem,) in loader("vis_ids"):
        pred = torch.einsum("k,kbjhw->bjhw", w, member_probs(members, inputs, mask.shape[-2:])).argmax(1)[0]
        save_pred(pred.byte().cpu().numpy(), pred_dir / f"{stem}.png")

    print(f"{name}: {a.tune_on} mIoU tuned {m_val['miou']:.4f}")
    for split, eq, tu in report:
        print(f"  {split} mIoU equal {eq:.4f}, tuned {tu:.4f}")
        for r, v in info["leave_one_out_" + split].items():
            print(f"    without {r}: {v['miou']:.4f}")


if __name__ == "__main__":
    main()
