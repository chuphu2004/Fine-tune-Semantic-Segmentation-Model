"""pipeline.md §10: rebuild results/leaderboard.csv from every results/<run>/ (config.yaml + metrics_*.json)."""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import ROOT, load_yaml  # noqa: E402

COLUMNS = ["run_name", "model", "init", "hw", "total_iters", "train_hours", "miou_minival", "miou_test",
           "miou_test_tta", "map_test", "delta_vs_baseline", "owner"]
BASELINE = "segformer_b1__zeroshot"  # team baseline (pipeline.md §7)
LOG_EVERY = 50  # src/train.py logs sec_per_iter averaged over 50 iters


def miou(d, tag, key="miou"):
    p = d / f"metrics_{tag}.json"
    v = json.loads(p.read_text(encoding="utf-8")).get(key) if p.exists() else None
    return "" if v is None else round(v, 4)


def train_hours(d):
    p = d / "train_log.csv"
    if not p.exists():
        return 0
    rows = csv.DictReader(p.open(encoding="utf-8"))
    return round(sum(float(r["sec_per_iter"]) * LOG_EVERY for r in rows if r["sec_per_iter"]) / 3600, 2)


def main():
    rows = []
    for d in sorted((ROOT / "results").iterdir()):
        if not (d / "config.yaml").exists():
            continue
        cfg = load_yaml(d / "config.yaml")
        # Vanh's B0 runs store total_iters at the top level and wall time in JSON.
        if "model_key" not in cfg and cfg["model"].get("name") == "segformer_b0":
            summary = d / "train_summary.json"
            hours = 0 if cfg.get("pretrained_only") else ""
            if summary.exists():
                seconds = json.loads(summary.read_text(encoding="utf-8")).get("train_seconds")
                if seconds is not None:
                    hours = round(seconds / 3600, 2)
            rows.append({
                "run_name": d.name, "model": cfg["model"]["name"], "init": cfg["model"].get("init", ""),
                "hw": "-" if cfg.get("pretrained_only") else cfg["hw"]["name"],
                "total_iters": cfg.get("total_iters") or 0, "train_hours": hours,
                "miou_minival": miou(d, "minival"), "miou_test": miou(d, "test"),
                "miou_test_tta": miou(d, "test_tta"), "map_test": miou(d, "test", "map"),
                "owner": "VANH",
            })
            continue
        parts = d.name.split("__")
        rows.append({"run_name": d.name, "model": cfg["model_key"], "init": cfg["model"].get("init", ""),
                     "hw": "-" if cfg.get("pretrained_only") or cfg.get("ensemble") else cfg["hw"]["name"],
                     "total_iters": cfg["train"]["total_iters"] or 0, "train_hours": train_hours(d),
                     "miou_minival": miou(d, "minival"), "miou_test": miou(d, "test"),
                     "miou_test_tta": miou(d, "test_tta"), "map_test": miou(d, "test", "map"),
                     "owner": parts[2] if len(parts) > 2 else ""})
    base = next((r["miou_test"] for r in rows if r["run_name"] == BASELINE), "")
    for r in rows:
        r["delta_vs_baseline"] = round(r["miou_test"] - base, 4) if r["miou_test"] != "" and base != "" else ""
    with open(ROOT / "results/leaderboard.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(" | ".join(str(r[c]) for c in COLUMNS))


if __name__ == "__main__":
    main()
