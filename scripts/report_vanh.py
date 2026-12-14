"""Đồng bộ kết quả thực đo vào lịch sử và báo cáo của Việt Anh."""
import argparse
import csv
from datetime import datetime, timezone
from hashlib import file_digest
import json
from pathlib import Path

from scripts.update_leaderboard_vanh import write_table
from src.segformer_b0.utils import atomic_write, checkpoint_dir, load_yaml, run_dir

FIELDS = "date run_name commit model data_version change_vs_prev total_iters train_hours miou_minival miou_test miou_test_tta map_test delta_vs_baseline status".split()


def report(names, baseline, destination):
    history = destination / "train_history.csv"
    rows = {}
    if history.exists():
        with history.open(newline="", encoding="utf-8") as stream:
            rows.update((r["run_name"], r) for r in csv.DictReader(stream))
    for name in names:
        directory = run_dir(name)

        def read(filename):
            path = directory / filename
            return json.loads(path.read_text()) if path.is_file() else {}

        cfg = load_yaml(directory / "config.yaml")
        summary = read("train_summary.json")
        val, test = read("metrics_minival.json"), read("metrics_test.json")
        tta, bench = read("metrics_test_tta.json"), read("benchmark.json")
        loss_label = {"ce": "CE", "ce_dice": "CE+Dice", "weighted_ce": "Weighted CE"}.get(
            cfg["model"]["loss"], cfg["model"]["loss"]
        )
        if cfg["hw"].get("rare_crop"):
            crop_label = "rare_crop"
        elif cfg["hw"].get("light_crop"):
            crop_label = "crop ưu tiên đèn"
        else:
            crop_label = "crop thường"
        parts = [loss_label, crop_label]
        if cfg["model"].get("lr_schedule") == "cosine":
            parts.append(f"cosine (head×{cfg['model']['head_lr_mult']})")
        if cfg["hw"].get("eval_short", cfg["hw"]["base_short"]) > 512:
            parts.append(f"eval {cfg['hw'].get('eval_short', cfg['hw']['base_short'])}p")
        if cfg.get("init_from"):
            parts.append("Stage2 Adapt")
        change = " · ".join(parts)
        timestamp = directory / ("train_summary.json" if summary else "config.yaml")
        reference = run_dir(baseline) / "metrics_test.json"
        delta = (test["miou"] - json.loads(reference.read_text())["miou"]
                 if test and reference.exists() else None)
        split_name = cfg["data"].get("train_split", "train")
        data_ver = (
            "data_v3" if split_name == "train_v3"
            else ("data_v2" if split_name == "train_v2"
                  else ("data_v1" if split_name == "train_v1" else "data_v0"))
        )
        values = (datetime.fromtimestamp(timestamp.stat().st_mtime, timezone.utc).date().isoformat(),
                  name, cfg.get("code_commit", "N/A"), cfg["model"]["name"], data_ver, change,
                  summary.get("completed_iters"), summary.get("train_seconds", 0)/3600 if summary else None,
                  val.get("miou"), test.get("miou"), tta.get("miou"), test.get("map"), delta,
                  "done" if summary else "incomplete")
        rows[name] = dict(zip(FIELDS, values))
        lines = [f"# {name}", "", f"VANH · data_v0 · {change}", "",
                 f"Đối chứng zero-shot: {baseline}. Chọn best.pt theo mIoU minival.", "",
                 "| Trường | Giá trị |", "|---|---|"]
        for k,v in {**rows[name], **cfg["hw"], **cfg["model"], "seed":cfg["seed"],
                    "pixel_acc_test":test.get("pixel_acc"), "macc_test":test.get("macc"),
                    **bench.get("plain", {})}.items():
            lines.append(f"| {k} | {v if v is not None else 'N/A'} |")
        lines.extend(["", "| Lớp | IoU minival | IoU test |", "|---|---:|---:|"])
        for cls, iou in val.get("per_class", {}).items():
            lines.append(f"| {cls} | {iou} | {test.get('per_class', {}).get(cls, 'N/A')} |")
        ckpt = checkpoint_dir(name) / "best.pt"
        if ckpt.exists():
            with ckpt.open("rb") as stream:
                lines.extend(["", f"Checkpoint `{ckpt}`", "", f"SHA-256 `{file_digest(stream, 'sha256').hexdigest()}`"])
        atomic_write(destination / "runs" / f"{name}.md",
                     lambda p: p.write_text("\n".join(lines) + "\n", encoding="utf-8"))
    write_table(history, FIELDS, ([r[k] if r[k] is not None else "N/A" for k in FIELDS] for r in rows.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report(args.runs, args.baseline, args.output)
