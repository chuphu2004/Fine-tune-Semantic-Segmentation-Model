"""So sánh các run B0 trên minival và chốt pilot trước khi mở tập test."""

import argparse
import json
from math import isclose

from scripts.update_leaderboard import write_table
from src.evaluate import read_metrics
from src.utils import load_yaml, run_dir, write_json


def select_pilot(pilots):
    rows = []
    reference = None
    for name in pilots:
        directory = run_dir(name)
        cfg = load_yaml(directory / "config.yaml")
        mcfg = cfg["model"]
        summary = json.loads((directory / "train_summary.json").read_text(encoding="utf-8"))
        metrics = read_metrics(name, "minival")
        if (cfg["pretrained_only"] or summary["completed_iters"] != cfg["total_iters"]
                or metrics["ckpt"] != "best.pt" or not isclose(summary["best_minival_miou"], metrics["miou"])):
            raise ValueError(f"{name}: cần run đã hoàn tất và kết quả minival từ best.pt.")

        head_lr = mcfg["lr"] * mcfg["head_lr_mult"]
        # Các điều kiện phải bằng nhau để chênh lệch chính là LR backbone.
        comparable = {
            "model": {key: value for key, value in mcfg.items() if key not in ("lr", "head_lr_mult")},
            "head_lr": head_lr,
            "hw": cfg["hw"],
            "seed": cfg["seed"],
            "total_iters": cfg["total_iters"],
            "train_sha256": cfg["train_sha256"],
            "data": cfg["data"],
            "minival_sha256": metrics["split_sha256"],
            "eval_res": metrics["eval_res"],
            "tta": metrics["tta"],
        }
        if reference is None:
            reference = comparable
        else:
            different = [key for key, value in comparable.items() if value != reference[key]]
            if different:
                raise ValueError(f"{name}: điều kiện khác run đầu ở {', '.join(different)}.")
        rows.append({
            "run_name": name, "backbone_lr": mcfg["lr"], "head_lr": head_lr,
            "seed": cfg["seed"], "total_iters": cfg["total_iters"],
            "best_iter": metrics["iter"], "miou_minival": metrics["miou"],
        })

    if len({row["backbone_lr"] for row in rows}) != len(rows):
        raise ValueError("Các run cần có learning rate backbone khác nhau.")
    # max giữ thứ tự nhập khi hòa điểm, notebook ưu tiên cấu hình ban đầu.
    winner = max(rows, key=lambda row: row["miou_minival"])["run_name"]
    results = run_dir(pilots[0]).parent
    columns = (*rows[0].keys(), "selected")
    table = [(*row.values(), row["run_name"] == winner) for row in rows]
    write_table(results / "pilot_minival.csv", columns, table)
    write_json(results / "pilot_selection.json", {"criterion": "miou_minival", "winner": winner, "runs": rows})
    for row in rows:
        print(f"{row['run_name']} | LR backbone {row['backbone_lr']:.1e} | "
              f"minival {row['miou_minival']:.2%}")
    print(f"Pilot được chọn: {winner}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilots", nargs="+", required=True)
    args = parser.parse_args()
    if len(set(args.pilots)) < 2 or len(set(args.pilots)) != len(args.pilots):
        parser.error("Cần ít nhất hai tên run khác nhau.")
    select_pilot(args.pilots)


if __name__ == "__main__":
    main()
