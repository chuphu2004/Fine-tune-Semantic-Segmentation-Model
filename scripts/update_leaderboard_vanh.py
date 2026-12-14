"""Tạo leaderboard và bảng per-class baseline → pilot từ kết quả đã đo."""

import argparse
import csv
import json
import os
from pathlib import Path

from src.segformer_b0.constants import CLASS_NAMES
from src.segformer_b0.evaluate import read_metrics
from src.segformer_b0.utils import atomic_write, load_yaml, run_dir


def write_table(path, fields, rows):
    def writer(temp):
        with temp.open("w", newline="", encoding="utf-8") as stream:
            table = csv.writer(stream)
            table.writerow(fields)
            table.writerows(rows)
    atomic_write(path, writer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", default="segformer_b0__zeroshot")
    parser.add_argument("--pilots", nargs="+", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    baseline = read_metrics(args.baseline, "test")
    base_dir = args.output or Path(os.environ.get("M33_RESULTS_DIR", "results"))
    rows = []
    for name in (args.baseline, *args.pilots):
        path = run_dir(name)
        cfg = load_yaml(path / "config.yaml")
        test = read_metrics(name, "test")
        minival = read_metrics(name, "minival")
        for key in ("split_sha256", "eval_res", "tta"):
            if test[key] != baseline[key]:
                raise ValueError(f"{name}: điều kiện đánh giá {key} khác baseline.")
        summary = path / "train_summary.json"
        hours = json.loads(summary.read_text())["train_seconds"] / 3600 if summary.is_file() else None
        tta_file = path / "metrics_test_tta.json"
        tta = json.loads(tta_file.read_text()) if tta_file.is_file() else {}
        rows.append((
            name, cfg["model"]["name"], cfg["model"]["init"], cfg["hw"]["name"],
            "" if cfg["pretrained_only"] else cfg["model"]["loss"],
            0 if cfg["pretrained_only"] else cfg["total_iters"], cfg.get("train_images", 0),
            minival["miou"], test["miou"], test["miou"] - baseline["miou"], hours, tta.get("miou"), test.get("map"), "VANH",
        ))
        if name == args.baseline:
            continue

        def compare_class(cls):
            before, after = baseline["per_class"][cls], test["per_class"][cls]
            return cls, before, after, after - before if before is not None and after is not None else None

        write_table(path / "benchmark_per_class.csv", ("class", "baseline_iou", "pilot_iou", "delta_iou"),
                    [compare_class(cls) for cls in CLASS_NAMES])
    write_table(
        base_dir / "leaderboard_vanh.csv",
        ("run_name", "model", "init", "hw", "loss", "total_iters", "train_images",
         "miou_minival", "miou_test", "delta_vs_baseline", "train_hours", "miou_test_tta", "map_test", "owner"),
        rows,
    )
    print(f"Đã cập nhật {base_dir / 'leaderboard_vanh.csv'}")


if __name__ == "__main__":
    main()
