"""Per-run report for progress/<name>/runs/<run>.md (README §0.3): every metric as a table + figures.

python scripts/report_run.py --run segformer_b1__gpu_12g__PHUW --prev segformer_b1__gpu_12g__PHU \
    --commit abf4fd7 --data-version data_v0 --out progress/phu/runs/segformer_b1__gpu_12g__PHUW.md

Reads results/<run>/ (config.yaml, env.txt, train_log.csv, metrics_*.json, confusion_*.npy, ap_hist_*.npy,
benchmark.json). Figures go to results/<run>/vis/. Text below the MANUAL marker in an existing report is kept.
"""
import argparse
import csv
import datetime
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.update_leaderboard import train_hours  # noqa: E402
from src.constants import CLASS_NAMES  # noqa: E402
from src.utils import ROOT, load_yaml, resolve  # noqa: E402

SPLITS = ("minival", "test", "test_tta")
MINORITY = {"rider": "P1", "bicycle": "P1", "train": "P1", "motorcycle": "P1",  # README §0.4
            "traffic light": "P2", "person": "P2", "traffic sign": "P2", "wall": "P2"}
MANUAL = "<!-- MANUAL: phần dưới dòng này viết tay, script giữ nguyên khi chạy lại -->"


def f4(v):
    return "N/A" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.4f}"


def delta(a, b):
    if a is None or b is None or np.isnan(a) or np.isnan(b):
        return "N/A"
    return f"{0.0 if abs(a - b) < 5e-5 else a - b:+.4f}"  # no "-0.0000"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


class Run:
    def __init__(self, name):
        self.name, self.dir = name, ROOT / "results" / name
        self.cfg = load_yaml(self.dir / "config.yaml")

    def metrics(self, split):
        p = self.dir / f"metrics_{split}.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def conf(self, split):
        p = self.dir / f"confusion_{split}.npy"
        return np.load(p).astype(np.float64) if p.exists() else None

    def hist(self, split):
        p = self.dir / f"ap_hist_{split}.npy"
        return np.load(p).astype(np.float64) if p.exists() else None

    def log(self):
        p = self.dir / "train_log.csv"
        return list(csv.DictReader(p.open(encoding="utf-8"))) if p.exists() else []


def per_class(conf):
    """-> dict of 19-vectors: iou, precision, recall, f1, share (GT pixel share)."""
    tp, gt, pr = np.diag(conf), conf.sum(1), conf.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"iou": tp / (gt + pr - tp), "precision": tp / pr, "recall": tp / gt,
                "f1": 2 * tp / (gt + pr), "share": gt / conf.sum()}


def flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def ap_of(m, n):
    v = (m or {}).get("per_class_ap", {}).get(n)
    return np.nan if v is None else v


# ---------------------------------------------------------------- figures
def heatmap(mat, title, path, cmap="viridis", vmin=0, vmax=1, fmt=lambda v: f"{100 * v:.0f}"):
    plt.figure(figsize=(12, 10.5))
    plt.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax)
    plt.colorbar(fraction=0.046)
    for i in range(len(CLASS_NAMES)):
        for j in range(len(CLASS_NAMES)):
            if abs(mat[i, j]) >= 0.01:
                dark = mat[i, j] < 0.6 if cmap == "viridis" else abs(mat[i, j]) > 0.6 * vmax
                plt.text(j, i, fmt(mat[i, j]), ha="center", va="center", fontsize=6.5,
                         color="white" if dark else "black")
    plt.xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=90)
    plt.yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    plt.xlabel("prediction")
    plt.ylabel("ground truth")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=110)
    plt.close()


def figures(run, prev, split):
    out = run.dir / "vis"
    out.mkdir(parents=True, exist_ok=True)
    figs = {}
    c = run.conf(split)
    if c is not None:
        rec = c / np.maximum(c.sum(1, keepdims=True), 1)
        prc = c / np.maximum(c.sum(0, keepdims=True), 1)
        heatmap(rec, f"{run.name} - {split}: confusion, row-normalized (recall %)", out / f"cm_{split}_recall.png")
        heatmap(prc, f"{run.name} - {split}: confusion, column-normalized (precision %)",
                out / f"cm_{split}_precision.png")
        figs["Ma trận dự đoán, chuẩn hoá theo hàng (recall %)"] = out / f"cm_{split}_recall.png"
        figs["Ma trận dự đoán, chuẩn hoá theo cột (precision %)"] = out / f"cm_{split}_precision.png"
        pc = prev.conf(split) if prev else None
        if pc is not None:
            d = rec - pc / np.maximum(pc.sum(1, keepdims=True), 1)
            lim = max(0.05, np.abs(d).max())
            heatmap(d, f"{run.name} - {prev.name} ({split}, recall points)", out / f"cm_{split}_diff_vs_prev.png",
                    cmap="RdBu", vmin=-lim, vmax=lim, fmt=lambda v: f"{100 * v:+.0f}")
            figs[f"Chênh lệch ma trận recall so với `{prev.name}` (xanh = tăng)"] = out / f"cm_{split}_diff_vs_prev.png"
    h = run.hist(split)
    if h is not None:
        fig, axes = plt.subplots(4, 5, figsize=(16, 12.5))
        for k, ax in enumerate(axes.flat):
            if k >= len(CLASS_NAMES):
                ax.axis("off")
                continue
            for r, style in ((run, "-"), (prev, "--")):
                hh = r.hist(split) if r else None
                if hh is None:
                    continue
                tp, fp = hh[k, 1, ::-1].cumsum(), hh[k, 0, ::-1].cumsum()
                if tp[-1] > 0:
                    ax.plot(tp / tp[-1], tp / np.maximum(tp + fp, 1), style, label=r.name.split("__")[-1])
            ax.set_title(CLASS_NAMES[k] + (f" ({MINORITY[CLASS_NAMES[k]]})" if CLASS_NAMES[k] in MINORITY else ""),
                         fontsize=9)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.02)
            ax.tick_params(labelsize=7)
            if k == 0:
                ax.legend(fontsize=7)
        fig.supxlabel("recall")
        fig.supylabel("precision")
        fig.suptitle(f"{run.name} - {split}: pixel PR curves per class")
        fig.tight_layout()
        fig.savefig(out / f"pr_curves_{split}.png", dpi=100)
        plt.close(fig)
        figs["Đường precision–recall từng class (nét liền = run này, nét đứt = run trước)"] = out / f"pr_curves_{split}.png"
    log = run.log()
    if log:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.2))
        for r, style in ((run, "-"), (prev, "--")):
            rows = r.log() if r else []
            if not rows:
                continue
            lab = r.name.split("__")[-1]
            a1.plot([int(x["iter"]) for x in rows], [float(x["loss"]) for x in rows], style, lw=0.8, label=lab)
            ev = [x for x in rows if x["minival_miou"]]
            a2.plot([int(x["iter"]) for x in ev], [float(x["minival_miou"]) for x in ev], style + "o", label=lab)
        a1.set(xlabel="iter", ylabel="train loss (mean of 50 iters)", title="loss")
        a2.set(xlabel="iter", ylabel="minival mIoU", title="minival mIoU")
        a1.legend()
        a2.legend()
        fig.tight_layout()
        fig.savefig(out / "train_curve.png", dpi=110)
        plt.close(fig)
        figs["Đường train"] = out / "train_curve.png"
    return figs


HISTORY = ["date", "run_name", "commit", "model", "data_version", "change_vs_prev", "total_iters", "train_hours",
           "miou_minival", "miou_test", "miou_test_tta", "map_test", "delta_vs_baseline", "status"]  # README §0.3


def upsert_history(path, run, base, date, a):
    """One row per run in train_history.csv (re-running the report replaces it, other rows kept)."""
    r4 = lambda m, k="miou": "" if not m or m.get(k) is None else round(m[k], 4)
    t, b = r4(run.metrics("test")), r4(base.metrics("test"))
    row = {"date": date, "run_name": run.name, "commit": a.commit, "model": run.cfg["model_key"],
           "data_version": a.data_version, "change_vs_prev": a.change, "total_iters": run.cfg["train"]["total_iters"],
           "train_hours": train_hours(run.dir), "miou_minival": r4(run.metrics("minival")), "miou_test": t,
           "miou_test_tta": r4(run.metrics("test_tta")), "map_test": r4(run.metrics("test"), "map"),
           "delta_vs_baseline": f"{t - b:+.4f}" if t != "" and b != "" else "",
           "status": "done" if t != "" else "dev (chưa chạy test)"}
    rows = list(csv.DictReader(path.open(encoding="utf-8"))) if path.exists() else []
    rows = [r for r in rows if r["run_name"] != run.name] + [row]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, HISTORY)
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------- report
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--prev", help="previous run of the same owner, for Δ columns")
    ap.add_argument("--baseline", default="segformer_b1__zeroshot")
    ap.add_argument("--split", default="test", help="split for per-class / confusion tables")
    ap.add_argument("--commit", default="", help="code commit the run was trained with")
    ap.add_argument("--data-version", default="data_v0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--history", help="progress/<name>/train_history.csv: add or replace this run's row")
    ap.add_argument("--change", default="", help="change_vs_prev text for --history")
    a = ap.parse_args(argv)
    run, base = Run(a.run), Run(a.baseline)
    prev = Run(a.prev) if a.prev else None
    cfg, out_md = run.cfg, ROOT / a.out
    rel = lambda p: Path(*[".."] * (len(out_md.relative_to(ROOT).parts) - 1), p.relative_to(ROOT)).as_posix()
    log = run.log()
    last = resolve(cfg["hw"]["ckpt_root"]) / run.name / "last.pt"  # gitignored, so its mtime survives branch switches (results/ files do not)
    date = datetime.date.fromtimestamp(last.stat().st_mtime) if last.exists() else datetime.date.today()
    md = [f"# {run.name}", "",
          f"Sinh bởi `scripts/report_run.py` ngày {datetime.date.today()}. Split cho bảng per-class / ma trận: "
          f"`{a.split}`. Baseline: `{base.name}`. Run trước: `{prev.name if prev else '—'}`.", ""]

    # 1. identity
    env = dict(line.split(" ", 1) for line in (run.dir / "env.txt").read_text(encoding="utf-8").splitlines()
               if " " in line)
    parts = run.name.split("__")
    md += ["## 1. Định danh", "", table(["Mục", "Giá trị"], [
        ["Run", f"`{run.name}`"], ["Owner", parts[2] if len(parts) > 2 else "—"],
        ["Ngày train xong", date], ["Commit code", f"`{a.commit}`" if a.commit else "—"],
        ["GPU", env.get("gpu", "—")], ["Python", env.get("python", "—")], ["torch", env.get("torch", "—")],
        ["transformers", env.get("transformers", "—")]]), ""]

    # 2-3. config + diff
    fc = {k: v for k, v in flat(cfg).items() if not k.startswith("data.")}
    md += ["## 2. Cấu hình", "", table(["Key", "Giá trị"], [[f"`{k}`", f"`{v}`"] for k, v in fc.items()]), ""]
    if prev:
        fp = {k: v for k, v in flat(prev.cfg).items() if not k.startswith("data.")}
        diff = [[f"`{k}`", f"`{fp.get(k, '—')}`", f"`{fc.get(k, '—')}`"] for k in sorted(set(fc) | set(fp))
                if k not in ("run_name",) and fc.get(k) != fp.get(k)]
        md += ["## 3. Thay đổi so với run trước", "",
               table(["Key", prev.name, run.name], diff) if diff else "Không khác cấu hình.", ""]

    # 4. data
    n_train = len((ROOT / "splits/train.txt").read_text().split())
    md += ["## 4. Dữ liệu", "", table(["Mục", "Giá trị"], [
        ["Phiên bản dữ liệu (README §0.6)", f"`{a.data_version}`"], ["Ảnh train", n_train],
        ["Ảnh minival / test", f"{len((ROOT / 'splits/minival.txt').read_text().split())} / "
                               f"{len((ROOT / 'splits/test.txt').read_text().split())}"],
        ["Lô dữ liệu thêm", "không (chưa có lô Release)"]]), ""]

    # 5. summary
    rows = []
    for s in SPLITS:
        m, c = run.metrics(s), run.conf(s)
        if not m:
            continue
        pc = per_class(c)
        bm = base.metrics(s) or base.metrics(s.replace("_tta", ""))
        pm = prev.metrics(s) if prev else None
        rows.append([s, f4(m["miou"]), f4(m.get("map")), f4(m["pixel_acc"]), f4(m["macc"]),
                     f4(np.nanmean(pc["precision"])), f4(np.nanmean(pc["f1"])),
                     delta(m["miou"], bm["miou"] if bm else None), delta(m["miou"], pm["miou"] if pm else None),
                     delta(m.get("map"), pm.get("map") if pm else None)])
    md += ["## 5. Tổng hợp chỉ số", "",
           "mAP: AP theo pixel từ xác suất softmax (one-vs-rest, bỏ pixel 255), trung bình 19 class (`src/metrics.py`).",
           "", table(["Split", "mIoU", "mAP", "Pixel acc", "mAcc (mean recall)", "Mean precision", "Mean F1",
                      "Δ mIoU vs baseline", "Δ mIoU vs run trước", "Δ mAP vs run trước"], rows), ""]

    # 6. per class
    m, c = run.metrics(a.split), run.conf(a.split)
    pc = per_class(c)
    pp = per_class(prev.conf(a.split)) if prev and prev.conf(a.split) is not None else None
    bp = per_class(base.conf(a.split))
    pm = prev.metrics(a.split) if prev else None
    rows = []
    for k, n in enumerate(CLASS_NAMES):
        rows.append([n, MINORITY.get(n, ""), f"{100 * pc['share'][k]:.2f}", f4(pc["iou"][k]), f4(pc["precision"][k]),
                     f4(pc["recall"][k]), f4(pc["f1"][k]), f4(ap_of(m, n)),
                     f4(pp["iou"][k]) if pp else "N/A", delta(pc["iou"][k], pp["iou"][k]) if pp else "N/A",
                     delta(ap_of(m, n), ap_of(pm, n)) if pm else "N/A",
                     f4(bp["iou"][k]), delta(pc["iou"][k], bp["iou"][k])])
    md += [f"## 6. Per-class ({a.split})", "",
           "Thiểu số: P1/P2 theo README §0.4. % pixel = tỉ lệ pixel GT của class trên split này (bỏ 255).", "",
           table(["Class", "Thiểu số", "% pixel", "IoU", "Precision", "Recall", "F1", "AP", "IoU run trước",
                  "Δ IoU", "Δ AP", "IoU baseline", "Δ IoU vs baseline"], rows), ""]
    mino = [k for k, n in enumerate(CLASS_NAMES) if n in MINORITY]
    md += ["Trung bình trên 8 class thiểu số:", "", table(
        ["Run", "mean IoU", "mean AP"],
        [[r.name, f4(np.nanmean(per_class(r.conf(a.split))["iou"][mino])),
          f4(np.nanmean([ap_of(r.metrics(a.split), CLASS_NAMES[k]) for k in mino]))]
         for r in [x for x in (base, prev, run) if x and x.conf(a.split) is not None]]), ""]

    # 7. top confusions
    off = c.copy()
    np.fill_diagonal(off, 0)
    rate = off / np.maximum(c.sum(1, keepdims=True), 1)
    prate = None
    if prev and prev.conf(a.split) is not None:
        p = prev.conf(a.split)
        prate = p / np.maximum(p.sum(1, keepdims=True), 1)
    top = np.dstack(np.unravel_index(np.argsort(-rate, axis=None)[:10], rate.shape))[0]
    md += [f"## 7. Top 10 cặp nhầm ({a.split})", "", "% = phần pixel GT của class bị dự đoán thành class kia.", "",
           table(["GT", "Dự đoán", "% pixel GT", "% run trước"],
                 [[CLASS_NAMES[i], CLASS_NAMES[j], f"{100 * rate[i, j]:.2f}",
                   f"{100 * prate[i, j]:.2f}" if prate is not None else "N/A"] for i, j in top]), ""]

    # 8. training curve
    if log:
        ev = [r for r in log if r["minival_miou"]]
        best = max(float(r["minival_miou"]) for r in ev)
        md += ["## 8. Lịch sử train (mỗi lần eval minival)", "", table(
            ["iter", "loss", "lr", "sec/iter", "minival mIoU", ""],
            [[r["iter"], r["loss"], r["lr"], r["sec_per_iter"], r["minival_miou"],
              "best" if float(r["minival_miou"]) == best else ""] for r in ev]), ""]

    # 9. benchmark
    bj = run.dir / "benchmark.json"
    if bj.exists():
        b = json.loads(bj.read_text(encoding="utf-8"))
        md += ["## 9. Benchmark", "", f"`scripts/benchmark.py`: {b['gpu']}, {b['precision']}, batch {b['batch']}, "
               f"input {b['input_hw'][0]}×{b['input_hw'][1]} → output {b['output_hw'][0]}×{b['output_hw'][1]}, "
               f"{b['iters']} lần đo.", "", table(["Mục", "Không TTA", "TTA (flip)"], [
                   ["Latency mean (ms)", b["plain"]["latency_ms_mean"], b["tta"]["latency_ms_mean"]],
                   ["Latency p50 / p90 (ms)", f"{b['plain']['latency_ms_p50']} / {b['plain']['latency_ms_p90']}",
                    f"{b['tta']['latency_ms_p50']} / {b['tta']['latency_ms_p90']}"],
                   ["FPS", b["plain"]["fps"], b["tta"]["fps"]],
                   ["Peak GPU memory (GB)", b["plain"]["peak_mem_gb"], b["tta"]["peak_mem_gb"]]]), "",
               table(["Mục", "Giá trị"], [["Tham số (M)", b["params_m"]], ["best.pt (MB)", b["best_pt_mb"] or "—"],
                                         ["Tổng iter", b["total_iters"]],
                                         ["sec/iter (đo đầu run)", b["train_sec_per_iter"] or "—"],
                                         ["Giờ train (từ train_log)", b["train_hours"]]]), ""]

    # 10. figures
    figs = figures(run, prev, a.split)
    figs[f"Per-class IoU ({a.split})"] = run.dir / "vis/per_class_iou.png"
    md += ["## 10. Hình", ""] + [f"**{t}**\n\n![{t}]({rel(p)})\n" for t, p in figs.items() if p.exists()]

    if a.history:
        upsert_history(ROOT / a.history, run, base, date, a)

    manual = "\n## 11. Nhận xét\n\n- ...\n"
    if out_md.exists() and MANUAL in (old := out_md.read_text(encoding="utf-8")):
        manual = old.split(MANUAL, 1)[1]
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(md) + "\n" + MANUAL + manual, encoding="utf-8")
    print("wrote", out_md.relative_to(ROOT), "+", len(figs), "figures")


if __name__ == "__main__":
    main()
