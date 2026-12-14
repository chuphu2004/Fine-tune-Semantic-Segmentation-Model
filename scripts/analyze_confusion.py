"""Phân tích confusion matrix: lớp yếu bị nhầm sang lớp nào và so sánh các kiểu TTA.

Ví dụ:
    python -m scripts.analyze_confusion --run-name <run> --tags test test_tta test_ms_tta test_bn1 \
        --output results/<run>/level0
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.segformer_b0.constants import CLASS_NAMES
from src.segformer_b0.utils import run_dir


def load_tag(run, tag):
    folder = run_dir(run)
    matrix_path = folder / f"confusion_{tag}.npy"
    metrics_path = folder / f"metrics_{tag}.json"
    if not matrix_path.is_file() or not metrics_path.is_file():
        return None, None
    return np.load(matrix_path), json.loads(metrics_path.read_text(encoding="utf-8"))


def top_confusions(matrix, k=3):
    """Với mỗi lớp GT, trả về k lớp dự đoán sai nhiều nhất (tỉ lệ trên tổng pixel GT của lớp)."""
    rows = []
    for index, name in enumerate(CLASS_NAMES):
        total = matrix[index].sum()
        if total == 0:
            rows.append((name, 0, None, []))
            continue
        recall = matrix[index, index] / total
        wrong = [(CLASS_NAMES[j], matrix[index, j] / total) for j in range(len(CLASS_NAMES)) if j != index]
        wrong.sort(key=lambda item: item[1], reverse=True)
        rows.append((name, int(total), float(recall), wrong[:k]))
    return rows


def save_heatmap(matrix, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    totals = matrix.sum(1, keepdims=True).astype(np.float64)
    normalized = np.divide(matrix, totals, out=np.zeros_like(matrix, dtype=np.float64), where=totals > 0)
    figure, axis = plt.subplots(figsize=(11, 9))
    image = axis.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    axis.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=70, ha="right", fontsize=8)
    axis.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES, fontsize=8)
    axis.set_xlabel("Dự đoán")
    axis.set_ylabel("Ground truth")
    axis.set_title(title)
    for i in range(len(CLASS_NAMES)):
        for j in range(len(CLASS_NAMES)):
            value = normalized[i, j]
            if value >= 0.02:
                axis.text(j, i, f"{value * 100:.0f}", ha="center", va="center", fontsize=6,
                          color="white" if value > 0.5 else "black")
    figure.colorbar(image, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--tags", nargs="+", default=["test", "test_tta", "test_ms_tta"])
    parser.add_argument("--weak", nargs="+", default=["wall", "truck", "rider", "terrain", "pole", "fence", "train"])
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    loaded = {tag: load_tag(args.run_name, tag) for tag in args.tags}
    loaded = {tag: value for tag, value in loaded.items() if value[0] is not None}
    if not loaded:
        raise FileNotFoundError(f"Không thấy confusion_*.npy nào của {args.run_name} cho {args.tags}")

    # 1. Bảng so sánh mIoU / mAP giữa các kiểu đánh giá
    summary_rows = []
    for tag, (_, metrics) in loaded.items():
        summary_rows.append({
            "tag": tag, "n_images": metrics.get("n_images"),
            "scales": " ".join(map(str, metrics.get("scales", [1.0]))), "flip": metrics.get("tta"),
            "miou": metrics["miou"], "map": metrics.get("map"), "pixel_acc": metrics.get("pixel_acc"),
        })
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    # 2. IoU từng lớp theo từng kiểu đánh giá
    with (out / "per_class_compare.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["class", *loaded])
        for name in CLASS_NAMES:
            writer.writerow([name, *(metrics["per_class"].get(name) for _, metrics in loaded.values())])

    # 3. Top nhầm lẫn của từng lớp + heatmap cho từng tag
    lines = [f"# Phân tích nhầm lẫn · `{args.run_name}`", ""]
    lines += ["| Đánh giá | Số ảnh | Scales | Flip | mIoU | mAP |", "|---|---:|---|---|---:|---:|"]
    for row in summary_rows:
        mean_ap = f"{row['map']:.2%}" if row["map"] is not None else "—"
        lines.append(f"| `{row['tag']}` | {row['n_images']} | {row['scales']} | {row['flip']} | "
                     f"{row['miou']:.2%} | {mean_ap} |")
    for tag, (matrix, metrics) in loaded.items():
        save_heatmap(matrix, out / f"confusion_{tag}.png", f"{args.run_name} · {tag} (% theo hàng GT)")
        rows = top_confusions(matrix)
        with (out / f"top_confusions_{tag}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["class", "gt_pixels", "iou", "recall", "top1", "top1_pct", "top2", "top2_pct", "top3", "top3_pct"])
            for name, total, recall, wrong in rows:
                flat = [item for pair in wrong for item in (pair[0], round(pair[1], 4))]
                writer.writerow([name, total, metrics["per_class"].get(name), recall, *flat])
        lines += ["", f"## `{tag}` — lớp yếu bị nhầm sang đâu (% pixel GT)", "",
                  "| Lớp | IoU | Recall | Nhầm nhiều nhất |", "|---|---:|---:|---|"]
        for name, total, recall, wrong in rows:
            if name not in args.weak:
                continue
            iou = metrics["per_class"].get(name)
            iou_text = f"{iou:.2%}" if iou is not None else "—"
            recall_text = f"{recall:.2%}" if recall is not None else "— (0 pixel GT)"
            wrong_text = ", ".join(f"`{cls}` {pct:.1%}" for cls, pct in wrong) or "—"
            lines.append(f"| `{name}` | {iou_text} | {recall_text} | {wrong_text} |")
    report = "\n".join(lines) + "\n"
    (out / "confusion_report.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"Đã ghi báo cáo vào {out}")


if __name__ == "__main__":
    main()
