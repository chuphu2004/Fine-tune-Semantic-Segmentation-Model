"""Build the self-contained SegFormer-B0 model report (v0-v8) from results/."""
import base64
import csv
import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "progress" / "vietanh" / "MODEL_REPORT.html"
CLASSES = [
    "road", "sidewalk", "building", "wall", "fence", "pole", "traffic light",
    "traffic sign", "vegetation", "terrain", "sky", "person", "rider", "car",
    "truck", "bus", "train", "motorcycle", "bicycle",
]
EVALS = ["minival", "test", "test_tta", "test_ms_tta", "test_bn1", "test_bn1_tta"]
EVAL_LABEL = {
    "minival": "Mini-val", "test": "Test BDD", "test_tta": "Test BDD · Flip",
    "test_ms_tta": "Test BDD · MS-Flip", "test_bn1": "Test BN1",
    "test_bn1_tta": "Test BN1 · Flip",
}

VERSIONS = {
    "v0": ("BDD100K gốc (data_v0)", 6500,
           "Fine-tune Cross-Entropy 20 epoch; so sánh control với light_crop (ưu tiên crop chứa đèn giao thông)."),
    "v1": ("data_v1 = 6.500 + 2.400 ảnh ACDC/NightCity/Mapillary", 8900,
           "Thêm dữ liệu ngoài lọc lớp yếu; huấn luyện 2 giai đoạn (Stage 2 thích nghi BDD100K, 4 epoch)."),
    "v2": ("data_v1", 8900,
           "0,75 CE + 0,25 Soft Dice, head_lr_mult 4, Cosine LR, RareCrop, eval 720p; Stage 2 10 epoch."),
    "v3": ("data_v2 = data_v1 + 150 ảnh AL/SAM + 179 ảnh bdd_enrich", 9229,
           "Giữ công thức v2, mở rộng dữ liệu bằng Active Learning + SAM."),
    "v4": ("data_final_bn1 = 6.500 + 1.517 ảnh bonus đã QC", 8017,
           "Đổi sang bộ bonus đã QC của nhóm; Stage 2 10 epoch."),
    "v5": ("data_final_bn1", 8017,
           "EMA 0,999, base_short 720, RareCrop mới (bỏ train), 26 epoch; Stage 2 4 epoch CE + Lovász."),
    "v6": ("data_final_bn1", 8017,
           "Cân lại trọng số RareCrop; Stage 2 quay về CE + Dice, 5 epoch."),
    "v7": ("data_final_bn1", 8017,
           "Thêm OHEM Cross-Entropy ở Stage 1; Stage 2 CE + Dice 5 epoch."),
    "v8": ("data_final_bn1", 8017,
           "Công thức v6 + BLV (Balancing Logit Variation, CVPR 2023), train lại từ pretrained Cityscapes."),
}
V8_S1 = "segformer_b0__kaggle_vanh_v8_blv_e26_b4_a2"
# The run that stands for each version in per-version charts.
MAIN_SUFFIX = {
    "v0": "ce_light_crop_e20_b4_a2", "v1": "ce_control_e20_b4_a2__adapt_e4",
    "v8": "v8_blv_e26_b4_a2",
}
# Numbers found only in progress markdown files. They are not backed by any output
# artifact, so they appear in the historical note only, never in tables or charts.
HISTORY = [
    ("v0 · Colab CE 8.000 bước", "Mini-val / Test BDD", "49,83 / 56,92", "PROGRESS.md"),
    ("v0 · pilot 10 epoch, CE thường / CE crop đèn", "Mini-val", "49,72 / 50,16", "PROGRESS.md"),
    ("v4 · Stage 2", "Test BDD MS-Flip (mIoU / mAP)", "60,57 / 77,38", "PROGRESS.md, FINETUNE_REPORT.md"),
    ("v5 · Stage 2, sáng / chiều / tối", "Test BN1 thường", "60,68 / 65,44 / 43,15", "FINETUNE_REPORT.md"),
    ("v5 · Stage 2, sáng / chiều / tối", "Test BN1 Flip", "61,26 / 65,81 / 43,49", "FINETUNE_REPORT.md"),
]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def parse_yaml(path):
    """Minimal reader for the flat nested configs written by the trainer."""
    root, stack, pending = {}, [], None
    stack.append((-1, root))
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        text = line.strip()
        if text.startswith("- "):
            if pending:
                parent, key = pending
                if not isinstance(parent[key], list):
                    parent[key] = []
                parent[key].append(text[2:])
            continue
        key, _, value = text.partition(":")
        value = value.strip()
        while indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if value:
            parent[key] = value
        else:
            parent[key] = {}
            stack.append((indent, parent[key]))
            pending = (parent, key)
    return root


def pct(value):
    return None if value is None else value * 100


def load_eval(path):
    data = read_json(path)
    per_class = data.get("per_class") or {}
    return {
        "miou": pct(data.get("miou")), "pa": pct(data.get("pixel_acc")),
        "macc": pct(data.get("macc")), "map": pct(data.get("map")),
        "cls": [pct(per_class.get(c)) for c in CLASSES] if per_class else None,
        "n": data.get("n_images"), "sha": data.get("split_sha256"),
    }


def load_log(path):
    rows = read_csv(path)
    loss = [[int(r["iter"]), round(float(r["loss"]), 4)] for r in rows if r.get("loss")]
    step = max(1, len(loss) // 140)
    mv = [[int(r["iter"]), round(float(r["minival_miou"]) * 100, 3)]
          for r in rows if r.get("minival_miou")]
    return {"loss": loss[::step], "mv": mv}


def load_confusion(path):
    rows = list(csv.reader(path.open(encoding="utf-8-sig", newline="")))[1:]
    out = []
    for row in rows:
        counts = [int(x) for x in row[1:]]
        total = sum(counts) or 1
        out.append([round(c * 100 / total, 2) for c in counts])
    return out


def load_counts(path):
    """Pixel-count confusion matrix (rows: ground truth), with the class order verified."""
    rows = list(csv.reader(path.open(encoding="utf-8-sig", newline="")))
    assert rows[0][1:] == CLASSES, f"{path}: unexpected column order"
    assert [r[0] for r in rows[1:]] == CLASSES, f"{path}: unexpected row order"
    return [[int(x) for x in r[1:]] for r in rows[1:]]


def matrix_miou(matrix):
    ious = []
    for i in range(len(CLASSES)):
        tp = matrix[i][i]
        union = sum(matrix[i]) + sum(row[i] for row in matrix) - tp
        assert union, f"class {CLASSES[i]} is absent"
        ious.append(tp / union)
    return sum(ious) / len(ious)


def combined_miou(run, tta):
    """mIoU of BDD100K test plus Bonus test, from the summed pixel counts of one checkpoint."""
    folder = ROOT / run["dir"]
    suffix = "_tta" if tta else ""
    matrices, stamps = [], set()
    for name, images in ((f"test{suffix}", 1000), (f"test_bn1{suffix}", 996)):
        meta = read_json(folder / f"metrics_{name}.json")
        assert meta["n_images"] == images, f"{run['label']} {name}: {meta['n_images']} images"
        assert meta["tta"] is tta, f"{run['label']} {name}: wrong inference mode"
        matrix = load_counts(folder / f"confusion_{name}.csv")
        assert abs(matrix_miou(matrix) - meta["miou"]) < 1e-9, f"{run['label']} {name}: matrix != JSON"
        stamps.add((meta["ckpt"], meta["iter"]))
        matrices.append(matrix)
    assert len(stamps) == 1, f"{run['label']}: different checkpoints {stamps}"
    merged = [[x + y for x, y in zip(a, b)] for a, b in zip(*matrices)]
    return matrix_miou(merged) * 100


def version_of(name):
    """Training round of a run, from its name."""
    if "v2_al_" in name:
        return "v3"
    if "final_bn1" in name:
        return "v4"
    found = re.search(r"_(v\d)_", name)
    return found.group(1) if found else "v0"


def run_label(version, name):
    stage = 2 if "__adapt" in name else 1
    variant = ""
    if version in ("v0", "v1"):
        variant = " light_crop" if "light_crop" in name else " control"
    return f"{version}{variant} S{stage}", stage


def load_runs():
    runs = []
    folders = [f for f in RESULTS.iterdir() if (f / "train_summary.json").exists()]
    for folder in sorted(folders, key=lambda f: (version_of(f.name), f.name)):
            version = version_of(folder.name)
            label, stage = run_label(version, folder.name)
            summary = read_json(folder / "train_summary.json")
            evals = {k: load_eval(folder / f"metrics_{k}.json")
                     for k in EVALS if (folder / f"metrics_{k}.json").exists()}
            # v4 wrote the BDD test result a second time under the BN1 file name.
            bn1, bdd = evals.get("test_bn1"), evals.get("test")
            if bn1 and bdd and bn1["sha"] == bdd["sha"]:
                del evals["test_bn1"]
            suffix = MAIN_SUFFIX.get(version)
            main = folder.name.endswith(suffix) if suffix else stage == 2
            bench = folder / "benchmark.json"
            log = folder / "train_log.csv"
            runs.append({
                "id": folder.name, "v": version, "label": label, "stage": stage, "main": main,
                "iters": summary["completed_iters"], "epochs": summary["completed_epochs"],
                "secs": summary["train_seconds"], "evals": evals,
                "cfg": parse_yaml(folder / "config.yaml"),
                "bench": read_json(bench) if bench.exists() else None,
                "log": load_log(log) if log.exists() else None,
                "dir": folder.relative_to(ROOT).as_posix(),
            })
    return runs


def load_shifts(runs):
    """BN1 per-time-of-day mIoU, keyed by version."""
    out = {}
    for version in ("v6", "v7", "v8"):
        folder = next(RESULTS.glob(f"*_{version}_*/shifts"))
        out[version] = {}
        for key, name in (("test_bn1", "bn1_shifts_summary.csv"),
                          ("test_bn1_tta", "bn1_shifts_tta_summary.csv")):
            out[version][key] = {r["group"]: round(float(r["miou"]) * 100, 4)
                                 for r in read_csv(folder / name) if r["group"] != "all"}
    return out


# ---------- formatting helpers ----------
def num(value, digits=2):
    if value is None:
        return "—"
    return f"{value:,.{digits}f}".replace(",", "\0").replace(".", ",").replace("\0", ".")


def signed(value):
    return "—" if value is None else ("+" if value >= 0 else "−") + num(abs(value))


def esc(value):
    return html.escape(str(value))


def val(run, key, field="miou"):
    ev = run["evals"].get(key)
    return None if ev is None else ev.get(field)


def cell(run, key, field="miou"):
    return num(val(run, key, field))


def table(head, rows, left=1, cls=""):
    def tr(cells, tag, row_cls=""):
        inner = "".join(
            f'<{tag}{" class=l" if i < left else ""}>{c}</{tag}>' for i, c in enumerate(cells))
        return f"<tr{row_cls}>{inner}</tr>"
    body = "".join(tr(r[1], "td", f' class="{r[0]}"' if r[0] else "") for r in rows)
    return (f'<div class="scroll"><table class="{cls}"><thead>{tr(head, "th")}</thead>'
            f"<tbody>{body}</tbody></table></div>")


def section(anchor, title, sub, body):
    return (f'<section class="card" id="{anchor}"><h2>{title}</h2>'
            f'<p class="sub">{sub}</p>{body}</section>')


# Fixed visualisation ids (all in test) picked to illustrate two error types.
EXAMPLES = [
    ("7ed0f644-ac730001", "Cảnh tối", "Cả hai checkpoint đều gán phần lớn vùng trời, cây và công trình phía trên "
     "thành road."),
    ("80c62ee8-84822a04", "Xe lớn sát mép ảnh", "Xe buýt trường học bên trái bị cả hai checkpoint gán sai ở phần "
     "lớn thân xe."),
]


def class_iou(run, key, name):
    return run["evals"][key]["cls"][CLASSES.index(name)]


def examples(pair):
    blocks = []
    for stem, title, note in EXAMPLES:
        figures = []
        for run in pair:
            image = ROOT / run["dir"] / "vis" / f"grid_{stem}.png"
            data = base64.b64encode(image.read_bytes()).decode("ascii")
            figures.append(
                f'<figure><img src="data:image/png;base64,{data}" alt="{esc(run["label"])} {stem}" loading="lazy">'
                f"<figcaption>{esc(run['label'])} · tập test BDD100K · ID {stem} · inference thường (không TTA)"
                "</figcaption></figure>")
        blocks.append(f"<h3>{title}</h3><p class='sub'>{note}</p><div class='multi'>{''.join(figures)}</div>")
    return ("".join(blocks) +
            "<p class='sub'>Mỗi lưới gồm ảnh gốc, nhãn chuẩn, dự đoán và pixel sai (đỏ: sai, đen: bỏ qua). Ảnh lấy "
            "từ thư mục <code>vis/</code> của run. Hai ảnh minh họa không đại diện cho toàn tập; lỗi truck → car và "
            "rider → bicycle xem ở ma trận nhầm lẫn phía trên.</p>")


def build():
    runs = load_runs()
    by_label = {r["label"]: r for r in runs}
    assert {r["v"] for r in runs} == set(VERSIONS), "missing a version"
    assert all(sum(r["main"] for r in runs if r["v"] == v) == 1 for v in VERSIONS)

    zero_dir = RESULTS / "segformer_b0__zeroshot"
    zero = {"label": "Zero-shot Cityscapes",
            "evals": {k: load_eval(zero_dir / f"metrics_{k}.json") for k in ("minival", "test")},
            "bench": read_json(zero_dir / "benchmark.json")}
    shifts = load_shifts(runs)
    selection = read_json(RESULTS / V8_S1 / "selection.json")
    a, b = by_label["v8 S1"], by_label["v6 S2"]

    # Guard the headline numbers against the values recorded in the progress notes.
    for label, key, expected in (
        ("v4 S2", "test", 59.80), ("v5 S2", "test_ms_tta", 60.82), ("v6 S2", "test", 60.11),
        ("v6 S2", "test_ms_tta", 60.90), ("v8 S1", "test", 59.26), ("v8 S1", "minival", 53.25),
    ):
        got = val(by_label[label], key)
        assert abs(got - expected) < 0.01, f"{label} {key}: {got} != {expected}"
    assert abs(val(zero, "test") - 44.31) < 0.01
    assert selection["submit"] == a["id"]

    shas = {}
    for key in EVALS:
        found = {r["evals"][key]["sha"] for r in runs if key in r["evals"]} - {None}
        shas[key] = found
    for key, found in shas.items():
        assert len(found) <= 1, f"split {key} differs between runs: {found}"

    total_iters = sum(r["iters"] for r in runs)
    total_hours = sum(r["secs"] for r in runs) / 3600

    # --- 2. candidates ---
    def shift(version, key, group):
        return shifts[version][key][group]

    def tile(label, key):
        return (f'<div class="tile"><div class="lab">{label}</div>'
                f'<div class="val">{num(val(a, key))} <small>/</small> {num(val(b, key))}</div>'
                f'<div class="delta">v8 S1 − v6 S2: {signed(val(a, key) - val(b, key))} điểm</div></div>')

    deltas = sorted(((x - y, c) for c, x, y in zip(CLASSES, a["evals"]["test"]["cls"],
                                                   b["evals"]["test"]["cls"])), reverse=True)
    gains = ", ".join(f"{c} {signed(d)}" for d, c in deltas[:4] if d > 0.005)
    losses = ", ".join(f"{c} {signed(d)}" for d, c in deltas[::-1][:4])
    up_count = sum(d > 0 for d, _ in deltas)
    night = shift("v8", "test_bn1", "toi") - shift("v6", "test_bn1", "toi")

    history_best = max((r for r in runs), key=lambda r: val(r, "minival"))
    assert history_best["label"] == "v2 S1"
    assert b["label"] == max((r for r in runs if "test" in r["evals"]), key=lambda r: val(r, "test"))["label"]
    s2 = by_label["v8 S2"]
    decision_rows = [
        ("", ["Chọn checkpoint trong lượt V8 (BLV)", "V8 Stage 1",
              f"Mini-val {num(val(a, 'minival'))}% so với {num(val(s2, 'minival'))}% của V8 Stage 2"]),
        ("", ["BDD test cao nhất quan sát được trong V0–V8", "V6 Stage 2",
              f"{num(val(b, 'test'))}% thường, {num(val(b, 'test_tta'))}% Flip, {num(val(b, 'test_ms_tta'))}% "
              "MS-Flip. Xếp hạng hồi cứu từ kết quả test"]),
        ("", ["Mini-val cao nhất trong lịch sử đã ghi nhận", "V2 Stage 1",
              f"{num(val(history_best, 'minival'))}% mini-val nhưng {num(val(history_best, 'test'))}% BDD test"]),
    ]
    rule_rows, scores = [], {}
    for run, name in ((b, "V6 Stage 2"), (a, "V8 Stage 1")):
        folder = ROOT / run["dir"]
        bonus = read_json(folder / "metrics_bonus_val.json")
        assert bonus["n_images"] == 217 and bonus["tta"] is False
        counts = [load_counts(folder / f"confusion_{k}.csv") for k in ("minival", "bonus_val")]
        assert abs(matrix_miou(counts[1]) - bonus["miou"]) < 1e-9
        pooled = matrix_miou([[x + y for x, y in zip(m, n)] for m, n in zip(*counts)]) * 100
        mean = (val(run, "minival") + bonus["miou"] * 100) / 2
        scores[name] = (mean, pooled)
        rule_rows.append(("", [name, num(val(run, "minival")), num(bonus["miou"] * 100), num(mean), num(pooled)]))
    assert all(scores["V8 Stage 1"][i] > scores["V6 Stage 2"][i] for i in (0, 1))
    rule_body = (
        "<h3>Chọn checkpoint trên mini-val và bonus val</h3>" +
        table(["Checkpoint", "Mini-val (500)", "Bonus val (217)", "Trung bình mIoU hai tập", "mIoU gộp 717 ảnh"],
              rule_rows) +
        "<p class='sub'>Hai cách tổng hợp cùng xếp V8 Stage 1 trên V6 Stage 2. Cột trung bình coi hai tập ngang nhau; "
        "cột gộp cộng ma trận nhầm lẫn nên mỗi pixel có trọng số như nhau. Bonus val được chấm sau khi train, trên "
        "RTX 4050 (chạy lại Bonus Test lệch dưới 0,001 điểm so với số Kaggle); hai checkpoint không train trên tập "
        "này. 147/217 ảnh bonus val là ảnh AI sinh.</p>")

    candidates = (
        '<div class="multi">'
        '<div class="tile pick"><div class="lab">Checkpoint được chọn trong lượt V8, theo mini-val</div>'
        f'<div class="val">V8 · Stage 1 (BLV)</div><p><code>results/{V8_S1}/selection.json</code> ghi tiêu chí '
        f'“{esc(selection["criterion"])}”, mốc so sánh V6 S2 = {num(selection["v6_s2_minival"] * 100)}% và mục '
        f'<code>submit</code> là V8 Stage 1. Đây là quyết định theo tiêu chí của lượt V8, không phải xếp hạng test.'
        '</p></div>'
        '<div class="tile"><div class="lab">BDD test cao nhất quan sát được</div>'
        f'<div class="val">V6 · Stage 2</div><p>Test BDD {num(val(b, "test"))}% và MS-Flip '
        f'{num(val(b, "test_ms_tta"))}%. Chọn model này nghĩa là đã nhìn vào test khi quyết định.</p></div>'
        "</div>" + table(["Phạm vi", "Checkpoint", "Căn cứ"], decision_rows, left=3, cls="wrap") +
        "<p class='sub' style='margin-top:14px'>Số trong ô: V8 S1 / V6 S2 (mIoU %).</p>"
        '<div class="tiles">' + "".join(tile(EVAL_LABEL[k], k) for k in EVALS) + "</div>"
        f"<p>Trên test BDD, V8 S1 <b>thấp hơn</b> V6 S2 {num(val(b, 'test') - val(a, 'test'))} điểm: "
        f"chỉ {up_count}/19 lớp tăng. Tăng nhiều nhất: {esc(gains)}. Giảm nhiều nhất: {esc(losses)}. "
        f"mIoU ảnh tối trên BN1 của V8 chênh {signed(night)} điểm so với V6. "
        f"Chênh lệch mini-val giữa V8 S1 và V8 S2 chỉ {num(val(a, 'minival') - val(s2, 'minival'), 3)} điểm trên "
        "500 ảnh với một seed, đây là mức chênh nhỏ. Mini-val và test có thể xếp hạng khác nhau, như trường hợp "
        "V2 Stage 1 ở bảng trên.</p>"
        "<p><b>Checkpoint chính: V8 Stage 1</b>, chọn theo tiêu chí mini-val cộng bonus val dưới đây; V6 Stage 2 được "
        "giữ làm tham chiếu điểm test.</p>" + rule_body)

    # --- 3. nine training rounds ---
    head = ["Lượt", "Số bước", "Giờ train", "Mini-val", "Test", "Test Flip", "MS-Flip", "mAP test"]
    rows = []
    for version, (data, images, change) in VERSIONS.items():
        rows.append(("grp", [f"<b>{version}</b> · {esc(data)} ({num(images, 0)} ảnh)<br>"
                             f"<span>{esc(change)}</span>"] + [""] * 7))
        for r in (r for r in runs if r["v"] == version):
            rows.append(("pick" if r["main"] else "", [
                esc(r["label"]), num(r["iters"], 0), num(r["secs"] / 3600),
                cell(r, "minival"), cell(r, "test"), cell(r, "test_tta"),
                cell(r, "test_ms_tta"), cell(r, "test", "map")]))
    rounds = (
        '<div id="chart-progress"></div>' + table(head, rows, cls="rounds") +
        "<p class='sub'>Dòng đậm là run đại diện của mỗi lượt (dùng cho biểu đồ). v8 dùng Stage 1 vì đó là "
        "run được chọn theo mini-val. Đơn vị điểm: %. Bảng chỉ gồm kết quả có artifact trong <code>results/</code>; "
        "số chỉ có trong ghi chép cũ nằm ở <a href='#history'>chú thích lịch sử</a>.</p>")
    budget_rows = []
    for version in VERSIONS:
        group = [r for r in runs if r["v"] == version]
        budget_rows.append(("", [version, ", ".join(esc(r["label"]) for r in group), str(len(group)),
                                 num(sum(r["iters"] for r in group), 0),
                                 num(sum(r["secs"] for r in group) / 3600)]))
    budget_rows.append(("pick", ["Tổng", "run có train_summary.json", str(len(runs)), num(total_iters, 0),
                                 num(total_hours)]))
    rounds += (
        f"<p><b>Ngân sách GPU:</b> {len(runs)} run, {num(total_iters, 0)} optimizer step, "
        f"{num(total_hours)} giờ train. Gồm mọi stage và biến thể có log trong <code>results/</code>; không "
        "gồm run Colab, pilot 10 epoch, thời gian đánh giá và thiết lập.</p>"
        "<details><summary>Chi tiết theo lượt</summary>" +
        table(["Lượt", "Run được tính", "Số run", "Optimizer step", "Giờ train"], budget_rows, left=2) +
        "</details>")

    # --- 4. data ---
    data_rows = [("", ["data_v0", "v0; Stage 2 của v1–v8", "6.500", "BDD100K gốc (splits/train.txt)"]),
                 ("", ["data_v1", "v1, v2 (Stage 1)", "8.900",
                       "+ ACDC 600 + NightCity 1.000 + Mapillary 800"]),
                 ("", ["data_v2", "v3 (Stage 1)", "9.229",
                       "+ 150 ảnh AL/SAM (BDD100K 100K) + 179 ảnh bdd_enrich_seg (140 iddaw, 39 nightcity)"]),
                 ("", ["data_final_bn1", "v4–v8 (Stage 1)", "8.017",
                       "6.500 gốc + 1.517 ảnh bonus đã QC (m33-data-bn-fn1/train)"])]
    data_body = (
        "<p>V0 dùng BDD100K gốc làm mốc. V1–V3 thử nghiệm các bộ bonus sơ bộ do Việt Anh tổng hợp, trước đợt kiểm "
        "tra và lọc cuối của nhóm. Từ V4 đến V8, Stage 1 dùng 6.500 ảnh BDD100K gốc cùng 1.517 ảnh Bonus Final đã "
        "được cả nhóm tổng hợp từ các nguồn của Việt Anh và các thành viên khác, sau đó kiểm tra và lọc lần cuối. "
        "Stage 2 fine-tune trên 6.500 ảnh BDD100K gốc.</p>"
        "<p>Bonus Final bổ sung ảnh cho lớp yếu và ảnh tối, gồm cả ảnh thật và ảnh AI sinh: ít nhất 1.046/1.517 ảnh train (<code>phu_dark</code>, <code>phu_night</code>, <code>m33</code>) và 174/996 ảnh Bonus Test là ảnh tổng hợp, trong đó 108 ảnh Bonus Test được vẽ lại từ ảnh BDD100K train. Đánh giá chính là test BDD100K gốc; Bonus Test là đánh giá bổ sung.</p>" +
        table(["Phiên bản", "Dùng cho", "Số ảnh", "Thành phần"], data_rows, left=4) +
        "<p>500 ảnh mini-val dùng để chọn checkpoint; 1.000 ảnh BDD100K Test dùng để báo cáo; 996 ảnh Bonus Test "
        "(BN1, có từ V4) gồm 332 ảnh mỗi ca sáng, chiều, tối và chỉ dùng để báo cáo. Dữ liệu và các split đã chốt "
        "với nhóm. QC bộ sáng: 913 cặp kiểm tra, giữ 844, loại 69 cặp nhãn AL+SAM lỗi (QC_DATA_BONUS_SANG.md).</p>"
        "<p class='sub'>Tên phiên bản dữ liệu và phiên bản train khác nhau: V2 train trên data_v1, còn data_v2 "
        "(9.229 ảnh) được dùng ở lượt V3. Theo báo cáo của Lưu Nhật Nam, SegMAN-S dùng mini-val 717 ảnh, còn "
        "SegFormer-B0 dùng 500 ảnh; cần đối chiếu phạm vi và phiên bản tập đánh giá trước khi so sánh trực tiếp "
        "hai báo cáo.</p>")

    # --- 5. TTA ---
    main_runs = [r for r in runs if r["main"]]
    tta_rows = [("", [esc(r["label"]), cell(r, "test"), cell(r, "test_tta"), cell(r, "test_ms_tta"),
                      cell(r, "test_bn1"), cell(r, "test_bn1_tta")]) for r in main_runs]
    tta_body = (
        '<div id="chart-tta"></div>' +
        table(["Run", "BDD thường", "BDD Flip", "BDD MS-Flip", "BN1 thường", "BN1 Flip"], tta_rows) +
        "<p class='sub'>Flip: trung bình ảnh gốc và ảnh lật (2 lượt). MS-Flip: thang 0,75 / 1,0 / 1,25 / 1,5 "
        "kèm lật (8 lượt). Không cần train lại, đổi bằng thời gian suy luận.</p>"
        "<p class='sub'>v4 không có kết quả BN1: file <code>metrics_test_bn1.json</code> trong "
        "thư mục run v4 trong <code>results/</code> thực chất là test BDD (1.000 ảnh, trùng SHA-256 và điểm), nên đã bị loại.</p>")
    plain_b, flip_b = b["bench"]["plain"], b["bench"]["tta"]
    tta_body += (
        "<h3>Đọc phần tăng do TTA</h3><ul class='notes'>"
        f"<li><b>Khác trọng số, cùng chế độ:</b> BDD thường, V6 S2 đạt {num(val(b, 'test'))}% còn V8 S1 đạt "
        f"{num(val(a, 'test'))}%.</li>"
        f"<li><b>Cùng checkpoint, khác chế độ:</b> trên V6 S2, Flip tăng {num(val(b, 'test_tta') - val(b, 'test'))} "
        f"điểm và MS-Flip tăng {num(val(b, 'test_ms_tta') - val(b, 'test'))} điểm so với inference thường.</li>"
        "<li><b>Cách suy luận của pipeline (từ v2, đầu vào 720×1280):</b> thường là 1 lượt, nội suy logits về kích "
        "thước nhãn rồi argmax. Flip là 2 lượt (ảnh gốc và ảnh lật), trung bình xác suất softmax rồi nội suy. "
        "MS-Flip là 8 lượt (thang 0,75 / 1,0 / 1,25 / 1,5, mỗi thang kèm lật), nội suy từng lượt về kích thước "
        "nhãn, softmax rồi lấy trung bình. Mã: <code>logits_at</code>, <code>probs_multiscale</code> trong "
        "<code>src/segformer_b0/models.py</code>.</li>"
        "<li><b>Phạm vi:</b> các artifact chỉ có kết quả TTA trên test (BDD và BN1); không tìm thấy log chọn cấu "
        "hình TTA trên mini-val. Cấu hình TTA là cấu hình báo cáo, không phải kết quả tuning.</li>"
        f"<li><b>Chi phí:</b> V6 S2 trên Tesla T4, FP16, batch 1, 720p đạt {num(plain_b['fps'])} FPS thường và "
        f"{num(flip_b['fps'])} FPS Flip. MS-Flip chưa có benchmark độ trễ.</li></ul>")

    # --- 5b. BDD100K test + Bonus test ---
    expected = {"v5 S2": (59.6473, 60.0446), "v6 S2": (59.7227, 60.0378),
                "v7 S2": (59.4027, 59.7628), "v8 S1": (59.4720, 59.9467)}
    combined = {}
    for label, values in expected.items():
        combined[label] = [combined_miou(by_label[label], tta) for tta in (False, True)]
        assert all(abs(g - e) < 5e-5 for g, e in zip(combined[label], values)), (label, combined[label])
    assert "test_bn1" not in by_label["v4 S2"]["evals"]
    assert max(combined, key=lambda k: combined[k][0]) == "v6 S2"
    assert num(combined["v5 S2"][1]) == num(combined["v6 S2"][1])
    names = {"v4 S2": "V4 Stage 2", "v5 S2": "V5 Stage 2", "v6 S2": "V6 Stage 2",
             "v7 S2": "V7 Stage 2", "v8 S1": "V8 BLV Stage 1"}
    combined_rows = [("", [name] + [num(v) for v in combined.get(label, (None, None))])
                     for label, name in names.items()]
    combined_body = (
        "<p>mIoU gộp của BDD100K Test (1.000 ảnh) và Bonus Test (996 ảnh), tổng cộng 1.996 ảnh, tính lại từ "
        "output đã lưu của cùng một checkpoint: cộng số đếm pixel của hai ma trận nhầm lẫn, tính IoU từng lớp "
        "rồi lấy trung bình 19 lớp. Các bảng điểm riêng vẫn được giữ để xem hiệu năng trên từng tập.</p>" +
        table(["Checkpoint", "Gộp · Thường", "Gộp · Flip TTA"], combined_rows) +
        "<p class='sub'>Nguồn: mIoU gộp được tính lại từ các ma trận nhầm lẫn <code>confusion_test*.csv</code> "
        "trong output Kaggle đã lưu. Đây là chỉ số báo cáo bổ sung; checkpoint vẫn được chọn theo tiêu chí "
        "mini-val đã ghi trong báo cáo.</p>"
        f"<p>V6 Stage 2 có mIoU gộp cao nhất ở chế độ thường trong các checkpoint đủ dữ liệu đối chiếu, đạt "
        f"{num(combined['v6 S2'][0])}%. Với Flip TTA, V5 Stage 2 và V6 Stage 2 đều hiển thị "
        f"{num(combined['v6 S2'][1])}% sau khi làm tròn; chênh lệch từ số gốc khoảng "
        f"{num(combined['v5 S2'][1] - combined['v6 S2'][1], 3)} điểm.</p>"
        '<ul class="notes">'
        "<li>V4 Stage 2 để —: <code>metrics_test_bn1.json</code> chứa 1.000 ảnh, cùng hash và cùng mIoU với BDD "
        "Test. Hai số BN1 cũ trong Markdown chưa có artifact xác thực và không dùng để tính điểm gộp.</li>"
        "<li>V8 dùng BLV Stage 1 vì checkpoint này có đủ ma trận BDD và Bonus ở cả hai chế độ; đây không phải "
        "kết quả BDD của BLV Stage 2.</li>"
        "<li>Không có MS-Flip và mAP gộp: điểm MS-Flip trên BDD vẫn ở bảng riêng; mAP gộp cần điểm dự đoán "
        "hoặc histogram tương thích, ma trận nhầm lẫn không đủ.</li></ul>")

    clean_rows, pooled_rows = [], []
    for label in ("v6 S2", "v8 S1"):
        run = by_label[label]
        folder = ROOT / run["dir"]
        bn1, pooled = [], []
        for suffix, key in (("", "test_bn1"), ("_tta", "test_bn1_tta")):
            meta = read_json(folder / f"metrics_bonus_test_clean{suffix}.json")
            assert meta["n_images"] == 888
            clean = load_counts(folder / f"confusion_bonus_test_clean{suffix}.csv")
            assert abs(matrix_miou(clean) - meta["miou"]) < 1e-9
            bdd = load_counts(folder / f"confusion_test{suffix}.csv")
            bn1 += [val(run, key), meta["miou"] * 100]
            pooled.append(matrix_miou([[x + y for x, y in zip(m, n)] for m, n in zip(bdd, clean)]) * 100)
            assert bn1[-1] > bn1[-2] and pooled[-1] > combined[label][len(pooled) - 1]
        clean_rows.append(("", [names[label]] + [num(v) for v in bn1]))
        pooled_rows.append(("", [names[label], num(combined[label][0]), num(pooled[0]),
                                 num(combined[label][1]), num(pooled[1])]))
    combined_body += (
        "<h3>Loại 108 ảnh AI vẽ lại từ BDD100K train</h3>"
        "<p>108 ảnh <code>phu_dark</code>/<code>phu_night</code> trong Bonus Test được vẽ lại từ ảnh train. "
        "Bảng dưới chấm lại v6 S2 và v8 S1 sau khi bỏ chúng (Bonus Test còn 888 ảnh, gộp còn 1.888 ảnh).</p>" +
        table(["Checkpoint", "Gộp · Thường (1.996)", "Gộp · Thường, đã loại (1.888)", "Gộp · Flip (1.996)",
               "Gộp · Flip, đã loại (1.888)"], pooled_rows) +
        table(["Checkpoint", "Bonus Test · Thường (996)", "Đã loại (888)", "Bonus Test · Flip (996)",
               "Đã loại (888)"], clean_rows) +
        "<p class='sub'>Bỏ 108 ảnh thì điểm tăng, nên các số có chúng không cao hơn số đã loại. Đây đều là ảnh đêm, "
        "nhóm khó nhất, nên phần tăng cũng phản ánh việc tập còn lại ít ảnh tối hơn; phép đo này không tách được "
        "riêng ảnh hưởng của việc đã thấy cảnh gốc. Cột đã loại được chấm trên RTX 4050, cùng mã đánh giá.</p>")

    # --- 6. time of day ---
    shift_rows = []
    for version, keys in shifts.items():
        for key, groups in keys.items():
            shift_rows.append(("", [f"{version} · {EVAL_LABEL[key]}"] +
                               [num(groups[g]) for g in ("sang", "chieu", "toi")] +
                               [signed(groups["toi"] - groups["chieu"])]))
    shift_body = (
        '<div id="chart-shift"></div>' +
        table(["Run", "Sáng", "Chiều", "Tối", "Tối − Chiều"], shift_rows) +
        "<p class='sub'>Đo trên test BN1, mỗi buổi 332 ảnh. v0–v5 không có artifact đo tách buổi (số v5 xem <a href='#history'>chú thích lịch sử</a>). mIoU chung tính từ "
        "toàn bộ pixel nên không bằng trung bình ba buổi.</p>")

    # --- 7. per class ---
    class_body = (
        '<div class="controls"><label>Tập <select id="c-eval"></select></label>'
        '<label>Run <select id="c-run"></select></label>'
        '<label>So với <select id="c-base"></select></label>'
        '<label>Thứ tự <select id="c-sort"><option value="id">ID lớp</option><option value="asc">Thấp lên cao</option>'
        '<option value="desc">Cao xuống thấp</option><option value="delta">Theo chênh lệch</option></select></label>'
        '<button id="c-csv">Tải CSV bảng này</button>'
        '</div><div class="scroll" id="class-table"></div>'
        '<h3>Ma trận nhầm lẫn trên test BDD</h3><p class="sub">Hàng là lớp thật, cột là lớp dự đoán, giá trị là % '
        'pixel thật của hàng. Đường chéo là recall.</p>'
        '<div class="controls"><label>Model <select id="m-run"></select></label></div>'
        '<div class="scroll" id="matrix"></div>')

    # --- 8. curves ---
    curve_body = (
        '<div class="controls"><label>Nhóm <select id="l-group"></select></label></div>'
        '<div class="legend" id="l-legend"></div>'
        '<div class="multi"><div><p class="panel-title">mIoU mini-val (%)</p><div id="chart-mv"></div></div>'
        '<div><p class="panel-title">Loss huấn luyện</p><div id="chart-loss"></div></div></div>'
        "<p class='sub'>Trục hoành: số bước tối ưu. Loss của các công thức khác nhau (CE, CE+Dice, OHEM, Lovász) "
        "không cùng thang đo, không nên so trực tiếp giữa chúng.</p>")

    # --- 9. configs ---
    def cfg_row(r):
        m, hw = r["cfg"]["model"], r["cfg"]["hw"]
        extra = []
        if "light_crop" in r["id"]:
            extra.append("light_crop")
        if m.get("ohem"):
            extra.append("OHEM " + ", ".join(f"{k}={v}" for k, v in m["ohem"].items()))
        if m.get("blv"):
            extra.append(f"BLV σ={m['blv'].get('sigma')}")
        crop = hw.get("crop_size")
        return ("", [
            esc(r["label"]), esc(m.get("loss", "—")), esc(m.get("lr", "—")),
            esc(m.get("head_lr_mult", "—")), esc(m.get("lr_schedule", "—")),
            esc(m.get("ema_decay", "—")), esc("×".join(crop) if crop else "—"),
            esc(hw.get("base_short", "—")), esc(hw.get("eval_short", "—")),
            "có" if hw.get("rare_crop") == "true" else "—",
            str(r["epochs"]), num(int(r["cfg"].get("train_images", 0)), 0),
            esc("; ".join(extra) or "—")])

    weight_runs = [r for r in runs if r["main"] and r["cfg"]["hw"].get("rare_crop_weights")]
    weight_classes = sorted({c for r in weight_runs for c in r["cfg"]["hw"]["rare_crop_weights"]},
                            key=CLASSES.index)
    weight_rows = [("", [c] + [esc(r["cfg"]["hw"]["rare_crop_weights"].get(c, "—")) for r in weight_runs])
                   for c in weight_classes]
    cfg_body = (
        "<p>SegFormer-B0 (3,72 triệu tham số, <code>best.pt</code> 14,3 MB), khởi tạo từ "
        "<code>nvidia/segformer-b0-finetuned-cityscapes-1024-1024</code>; FP16, batch 4 với tích lũy 2, "
        "weight decay 0,01, seed 42. Bảng dưới đọc từ <code>config.yaml</code> của từng run.</p>" +
        table(["Run", "Loss", "LR", "Head ×", "Lịch LR", "EMA", "Crop", "base_short", "eval_short",
               "RareCrop", "Epoch", "Ảnh train", "Khác"], [cfg_row(r) for r in runs]) +
        "<h3>Trọng số RareCrop theo lớp</h3>" +
        table(["Lớp"] + [esc(r["label"]) for r in weight_runs], weight_rows))

    # --- 10. latency ---
    bench_rows = []
    for r in [zero] + [r for r in runs if r["bench"]]:
        bn = r["bench"]
        if not bn:
            continue
        plain, tta = bn.get("plain") or {}, bn.get("tta") or {}
        bench_rows.append(("", [
            esc(r["label"]), "×".join(map(str, bn.get("input_hw", []))) or "—",
            num(plain.get("latency_ms_mean")), num(plain.get("fps")), num(plain.get("peak_mem_gb")),
            num(tta.get("latency_ms_mean")), num(tta.get("fps")), num(tta.get("peak_mem_gb"))]))
    bench_body = table(["Run", "Đầu vào", "ms/ảnh", "FPS", "VRAM GB", "Flip ms", "Flip FPS", "Flip VRAM"],
                       bench_rows) + (
        "<p class='sub'>Tesla T4, FP16, batch 1, 100 lượt đo, đầu ra 720×1280. Cột “Đầu vào” khác nhau giữa các "
        "giai đoạn nên không so tốc độ giữa hai nhóm như cùng một điều kiện. Chưa benchmark MS-Flip.</p>")

    # --- 11. full metrics ---
    full_rows = []
    for r in [zero] + runs:
        for key in EVALS:
            ev = r["evals"].get(key)
            if not ev:
                continue
            full_rows.append(("", [esc(r["label"]), EVAL_LABEL[key], num(ev["miou"]),
                                   num(ev["macc"]), num(ev["pa"]), num(ev["map"])]))
    full_body = ("<details><summary>Mở bảng " + str(len(full_rows)) + " lần đánh giá</summary>" +
                 table(["Run", "Tập", "mIoU", "mAcc", "Pixel acc", "mAP"], full_rows, left=2) +
                 "</details>")

    # --- 12. lessons ---
    v4, v5, v5s1, v7 = (by_label[k] for k in ("v4 S2", "v5 S2", "v5 S1", "v7 S2"))

    def change(before, after, names):
        return ", ".join(f"{n} {signed(class_iou(after, 'test', n) - class_iou(before, 'test', n))}" for n in names)

    watched = ["wall", "pole", "truck", "rider", "bicycle"]
    for version, groups in shifts.items():
        for key, g in groups.items():
            assert g["toi"] < min(g["sang"], g["chieu"]), (version, key)
    lessons = [
        "V2 đưa CE + Soft Dice, cosine, head_lr_mult 4, RareCrop và eval 720p vào cùng một đợt. Mức cải thiện là "
        "của cả cấu hình, không tách được cho từng yếu tố.",
        f"V5 có Lovász ở Stage 2. So V4 S2 → V5 S2 (test BDD, điểm): {change(v4, v5, watched)}. Hai bản còn khác "
        "ở EMA, base_short, lịch train và trọng số RareCrop, nên không quy được cho Lovász. Riêng V5 S1 → S2: "
        f"{change(v5s1, v5, watched)}.",
        f"V6 và V7 là đối chiếu gần nhất cho OHEM (config Stage 1 khác nhau ở loss). V7 S2 hơn ở wall và fence "
        f"({change(b, v7, ['wall', 'fence'])}), còn V6 S2 có mIoU BDD cao hơn "
        f"{num(val(b, 'test') - val(v7, 'test'))} điểm. Mỗi bên một lần chạy, seed 42.",
        f"V8 BLV (S1) đạt mini-val {num(val(a, 'minival'))}% so với {num(val(b, 'minival'))}% của V6 S2, nhưng "
        f"test BDD {num(val(a, 'test'))}% so với {num(val(b, 'test'))}%. Mỗi cấu hình một lần chạy.",
        "Tham chiếu ngoài: <a href='https://arxiv.org/abs/2306.02061'>Wang và cộng sự, BLV (CVPR 2023)</a>, Bảng 1, "
        "SegFormer MiT-B0 trên Cityscapes validation (160k iteration, crop 512×1024, batch 16): mIoU 76,85 → 77,09 "
        "(+0,24), lớp đuôi 67,58 → 68,91. Bài báo không nêu chế độ inference cho bảng này. Giao thức khác của dự "
        "án (BDD100K, CE + Dice), nên không suy ra mức tăng cho B0 ở đây.",
        "Ca tối là nhóm khó nhất trong mọi artifact đã kiểm chứng (V6–V8). Số liệu hiện có chưa đủ để quy nguyên "
        "nhân cho Stage 2.",
        "Lớp train có IoU gần 0 (dưới 0,1%) trên test BDD ở mọi lượt đại diện (trên BN1 thì khác 0); không loại "
        "lớp này khỏi trung bình.",
        "Mini-val và test lệch nhau đáng kể (khoảng 7 điểm mIoU); mini-val chỉ có rất ít ảnh chứa lớp hiếm.",
        "Test đã được xem qua nhiều vòng và mỗi cấu hình chỉ chạy một seed: các chênh lệch nhỏ không đủ để kết luận.",
        "Knowledge Distillation chưa được thử.",
    ]
    assert all((val(r, "test") is None) or r["evals"]["test"]["cls"][16] < 0.1 for r in main_runs)
    lesson_body = '<ul class="notes">' + "".join(f"<li>{t}</li>" for t in lessons) + "</ul>"

    history_body = (
        table(["Lượt", "Phép đo", "Giá trị (%)", "Nguồn Markdown"],
              [("", [esc(a_) + "<sup>†</sup>", esc(b_), c_, esc(d_)]) for a_, b_, c_, d_ in HISTORY], left=4) +
        "<p class='sub'>† Lấy từ file Markdown trong <code>progress/vietanh/</code> và <b>chưa đối chiếu được với "
        "output gốc</b>. Các số này không dùng trong bảng, biểu đồ, tổng số bước, tổng giờ hay kết luận.</p>"
        "<p class='sub'>V8 trong báo cáo là lượt BLV đã train xong (<code>results/*_v8_blv_*</code>). Phương án fine-tune "
        "thêm 3 epoch từ V6 là phương án trước đó và đã bỏ.</p>"
        "<p class='sub'>V4 không có artifact BN1 hợp lệ nên để — trong mọi bảng chính.</p>")

    # --- 13. sources ---
    v0 = by_label["v0 light_crop S1"]
    modes = {"minival": ("mini-val 500", "thường"), "test": ("test BDD 1.000", "thường"),
             "test_tta": ("test BDD 1.000", "Flip"), "test_ms_tta": ("test BDD 1.000", "MS-Flip"),
             "test_bn1": ("Bonus Test 996", "thường"), "test_bn1_tta": ("Bonus Test 996", "Flip")}
    trace_rows = []
    for run in (v0, b, a):
        for key, (split, mode) in modes.items():
            if key in run["evals"]:
                sha = run["evals"][key]["sha"]
                trace_rows.append(("", [f"<code>{esc(run['id'])}</code>", split, mode,
                                        f"<code>{esc(run['dir'])}/metrics_{key}.json</code>",
                                        f"<code>{sha[:16] + '…' if sha else '—'}</code>"]))
    for label in combined:
        run = by_label[label]
        for suffix, mode in (("", "thường"), ("_tta", "Flip")):
            trace_rows.append(("", [
                f"<code>{esc(run['id'])}</code>", "gộp 1.996", mode,
                f"<code>{esc(run['dir'])}/confusion_test{suffix}.csv</code><br>"
                f"<code>{esc(run['dir'])}/confusion_test_bn1{suffix}.csv</code>", "xem hai split thành phần"]))
    train_rows = [("", [f"<code>{esc(r['id'])}</code>", f"<code>{esc(r['cfg'].get('train_sha256', '—'))}</code>"])
                  for r in (v0, b, a)]
    trace_body = (
        "<details><summary>Bảng truy nguồn: V0 light_crop, V6 S2, V8 BLV S1 và test gộp</summary>" +
        table(["Run", "Split", "Inference", "File nguồn", "split_sha256 (rút gọn)"], trace_rows, left=5) +
        table(["Run", "train_sha256 (danh sách ảnh train, config.yaml)"], train_rows, left=2) +
        "<p class='sub'>Hai loại hash trên là hash danh sách split. Artifact không lưu hash của checkpoint.</p>"
        "</details>")
    sha_rows = [("", [EVAL_LABEL[k], f"<code>{next(iter(v))}</code>"]) for k, v in shas.items() if v]
    src_rows = [("", [esc(r["label"]), f"<code>{esc(r['dir'])}</code>"]) for r in runs]
    src_body = (
        "<p>Số đo lấy từ <code>metrics_*.json</code>, <code>train_summary.json</code>, <code>config.yaml</code>, "
        "<code>benchmark.json</code>, <code>train_log.csv</code>, <code>confusion_test.csv</code> và "
        "<code>bn1_shifts*_summary.csv</code>. "
        "Điểm làm tròn hai chữ số sau khi tính chênh lệch. File HTML được sinh bằng "
        "<code>python scripts/build_model_report.py</code>.</p>"
        "<p class='sub'>Trong các run có ghi SHA-256, mỗi tập đánh giá chỉ có một giá trị:</p>" +
        table(["Tập", "split_sha256"], sha_rows, left=2) + trace_body +
        "<details><summary>Thư mục của từng run</summary>" +
        table(["Run", "Đường dẫn"], src_rows, left=2) + "</details>")

    tiles = "".join(
        f'<div class="tile"><div class="lab">{lab}</div><div class="val">{v}</div><div class="delta">{d}</div></div>'
        for lab, v, d in (
            ("Lượt train", "9", f"v0–v8 · {len(runs)} run có log hoàn tất"),
            ("Tổng bước tối ưu", num(total_iters, 0), "không gồm run Colab và pilot"),
            ("Tổng giờ train", num(total_hours, 1), "Tesla T4, theo train_summary.json"),
            ("Zero-shot → tốt nhất", f"{num(val(zero, 'test'))} → {num(val(b, 'test'))}",
             f"test BDD, {signed(val(b, 'test') - val(zero, 'test'))} điểm (v6 S2)"),
        ))

    sections = [
        ("candidates", "Hai model ứng viên", "Tiêu chí chọn và tiêu chí điểm test cho hai kết quả khác nhau.",
         candidates),
        ("rounds", "Chín lượt train v0 → v8",
         "mIoU test BDD của run đại diện mỗi lượt, rồi bảng đầy đủ mọi run.", rounds),
        ("datasets", "Các phiên bản dữ liệu", "Mục đích từng giai đoạn, thành phần và các split.",
         data_body),
        ("tta", "mIoU trước và sau TTA", "Run đại diện mỗi lượt. Đơn vị %.", tta_body),
        ("combined", "Đánh giá gộp BDD100K Test + Bonus Test",
         "1.996 ảnh, chế độ thường và Flip TTA. Đơn vị %.", combined_body),
        ("shift", "mIoU theo buổi", "Test BN1, ảnh thường (không TTA) trên biểu đồ.", shift_body),
        ("classes", "IoU của 19 lớp", "Chọn tập, run và mốc so sánh.", class_body),
        ("examples", "Ví dụ lỗi trên ảnh", "V6 S2 và V8 S1 trên cùng ảnh test.", examples((b, a))),
        ("curves", "Đường học", "Lấy từ train_log.csv của từng run.", curve_body),
        ("config", "Cấu hình huấn luyện", "Những gì thay đổi giữa các run.", cfg_body),
        ("latency", "Độ trễ suy luận", "benchmark.json của từng run.", bench_body),
        ("full", "Bảng chỉ số đầy đủ", "Mỗi dòng là một lần đánh giá. mAP tính theo pixel, mAcc là recall "
         "trung bình các lớp.", full_body),
        ("lessons", "Bài học và giới hạn", "Tóm từ ghi chép tiến độ và kết quả đo.", lesson_body),
        ("history", "Chú thích lịch sử †", "Số chỉ có trong Markdown, chưa đối chiếu được với output gốc.",
         history_body),
        ("sources", "Nguồn dữ liệu và cách kiểm tra", "Mọi số liệu nằm trong một file này.", src_body),
    ]
    nav = "".join(f'<a href="#{s[0]}">{s[1]}</a>' for s in sections)

    payload = {
        "classes": CLASSES, "evalLabel": EVAL_LABEL,
        "runs": [{"label": r["label"], "v": r["v"], "main": r["main"], "log": r["log"],
                  "evals": {k: {"miou": e["miou"], "cls": e["cls"]} for k, e in r["evals"].items()}}
                 for r in runs],
        "zero": {k: {"miou": e["miou"], "cls": e["cls"]} for k, e in zero["evals"].items()},
        "shifts": shifts, "combined": combined,
        "matrix": {"v8 S1": load_confusion(ROOT / a["dir"] / "confusion_test.csv"),
                   "v6 S2": load_confusion(ROOT / b["dir"] / "confusion_test.csv")},
    }
    blob = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")

    page = TEMPLATE.replace("@@NAV@@", nav).replace("@@TILES@@", tiles)
    page = page.replace("@@SECTIONS@@", "".join(section(*s) for s in sections))
    page = page.replace("@@DATA@@", blob)
    assert not re.search(r"@@[A-Z]+@@", page)
    OUT.write_text(page, encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB), {len(runs)} runs, "
          f"{total_iters} iters, {total_hours:.2f} h")


TEMPLATE = r"""<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Báo cáo model SegFormer-B0 · Nguyễn Việt Anh · M33</title>
<style>
:root{color-scheme:light;--page:#f9f9f7;--surface:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--muted:#898781;
--grid:#e1e0d9;--axis:#c3c2b7;--border:rgba(11,11,11,.10);--s1:#2a78d6;--s2:#eb6834;--s3:#1baf7a;--up:#006300;--down:#c63c3b}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme=light])){color-scheme:dark;--page:#0d0d0d;--surface:#1a1a19;
--ink:#f0efec;--ink2:#c3c2b7;--grid:#2c2c2a;--axis:#383835;--border:rgba(255,255,255,.10);--s1:#3987e5;--s2:#d95926;--s3:#199e70;--up:#0ca30c;--down:#e66767}}
:root[data-theme=dark]{color-scheme:dark;--page:#0d0d0d;--surface:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--grid:#2c2c2a;
--axis:#383835;--border:rgba(255,255,255,.10);--s1:#3987e5;--s2:#d95926;--s3:#199e70;--up:#0ca30c;--down:#e66767}
*{box-sizing:border-box}html{scroll-behavior:smooth}
body{margin:0;background:var(--page);color:var(--ink);font:14px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1120px;margin:0 auto;padding:20px 16px 48px}
.top{display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;align-items:center}
.crumb{color:var(--ink2);font-size:13px;font-weight:600;letter-spacing:.04em}
button,select{font:inherit;font-size:13px;padding:4px 10px;border-radius:6px;border:1px solid var(--axis);background:var(--surface);color:var(--ink);cursor:pointer}
h1{font-size:28px;margin:18px 0 4px}h2{font-size:18px;margin:0 0 2px}h3{font-size:14px;margin:20px 0 4px}
nav{display:flex;flex-wrap:wrap;gap:4px 14px;margin:12px 0;padding:8px 0;border-top:1px solid var(--grid);border-bottom:1px solid var(--grid)}
nav a{color:var(--s1);text-decoration:none;font-size:13px}
.sub,.foot{color:var(--ink2);margin:0 0 10px;font-size:13px}
.card{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:16px 18px;margin:16px 0}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:8px 0}
.multi{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px 24px}
.tile{border:1px solid var(--border);border-radius:8px;padding:10px 12px}
.tile.pick{border:2px solid var(--s1)}
.tile .lab{color:var(--ink2);font-size:13px}.tile .val{font-size:24px;font-weight:600}.tile .val small{color:var(--muted)}
.tile .delta,.tile p{font-size:12.5px;color:var(--ink2);margin:2px 0 0}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
th,td{padding:5px 8px;border-bottom:1px solid var(--grid);text-align:right;white-space:nowrap}
th.l,td.l{text-align:left}th{color:var(--ink2);font-weight:600;vertical-align:bottom}
tr.pick td{font-weight:700}
tr.grp td{padding-top:14px;white-space:normal}tr.grp span{color:var(--ink2);font-size:12.5px}
.rounds tr.grp td:not(:first-child){display:none}.rounds tr.grp td:first-child{display:table-cell}
.up{color:var(--up)}.down{color:var(--down)}
.bar{display:inline-block;height:8px;border-radius:0 4px 4px 0;background:var(--s1);vertical-align:middle}
.barcell{width:40%;text-align:left}
.controls{display:flex;gap:16px;flex-wrap:wrap;margin:6px 0 10px;color:var(--ink2);font-size:13px}
.legend{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:13px;color:var(--ink2);margin:6px 0}
.legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}
.panel-title{font-size:13px;font-weight:600;color:var(--ink2);margin:6px 0}
.matrix{width:auto;font-size:11px}.matrix th,.matrix td{padding:2px 4px;border:1px solid var(--surface);min-width:30px;text-align:center}
.matrix th.col{writing-mode:vertical-rl;transform:rotate(180deg);text-align:left}
code{font-size:12px;overflow-wrap:anywhere}
details summary{cursor:pointer;color:var(--ink2);font-size:13px;margin-top:8px}
.notes li{margin:4px 0}.notes a{color:var(--s1)}
table.wrap td{white-space:normal;vertical-align:top}
figure{margin:0}figure img{width:100%;height:auto;border-radius:6px}figcaption{font-size:12px;color:var(--ink2);margin-top:4px}
svg{display:block;width:100%;height:auto}svg text{fill:var(--muted);font:11px system-ui,sans-serif}
#tip{position:fixed;z-index:10;pointer-events:none;background:var(--surface);border:1px solid var(--axis);border-radius:8px;
padding:7px 10px;font-size:12.5px;box-shadow:0 4px 14px rgba(0,0,0,.18);white-space:pre-line;display:none}
@media print{button,nav,.controls{display:none}.card{break-inside:auto;border:0;padding:0}body{font-size:11px}
th,td{padding:2px 4px}.scroll{overflow:visible}table{font-size:9px}}
</style>
</head>
<body>
<main>
<div class="top"><div class="crumb">M33 / NGUYỄN VIỆT ANH</div>
<div><button id="b-theme">Giao diện</button> <button id="b-csv">Tải CSV</button> <button id="b-print">In / PDF</button></div></div>
<h1>Báo cáo model SegFormer-B0</h1>
<p class="sub">Phân đoạn ngữ nghĩa · BDD100K và dữ liệu bổ sung · 19 lớp · Tesla T4 (Kaggle) · Nhánh <code>vanh</code> · Cập nhật 13/12/2026</p>
<nav>@@NAV@@</nav>
<div class="tiles">@@TILES@@</div>
@@SECTIONS@@
<p class="foot">M33 · Nguyễn Việt Anh · SegFormer-B0 · <a href="#">Về đầu trang ↑</a></p>
</main>
<div id="tip"></div>
<noscript><p>Hãy bật JavaScript để xem biểu đồ và bảng tương tác.</p></noscript>
<script id="data" type="application/json">@@DATA@@</script>
<script>
"use strict";
const D=JSON.parse(document.getElementById("data").textContent);
const $=id=>document.getElementById(id);
const fmt=(v,d=2)=>v==null?"—":v.toFixed(d).replace(".",",");
const sign=v=>v==null?"—":(v>=0?"+":"−")+fmt(Math.abs(v));
const NS="http://www.w3.org/2000/svg";
const tip=$("tip");
function el(tag,attrs,parent){const e=document.createElementNS(NS,tag);for(const k in attrs)e.setAttribute(k,attrs[k]);if(parent)parent.appendChild(e);return e}
function hover(node,text){node.addEventListener("mousemove",ev=>{tip.textContent=typeof text==="function"?text(ev):text;tip.style.display="block";
 tip.style.left=Math.min(ev.clientX+12,innerWidth-tip.offsetWidth-8)+"px";tip.style.top=(ev.clientY+12)+"px"});
 node.addEventListener("mouseleave",()=>tip.style.display="none")}
function legend(box,names){box.insertAdjacentHTML("beforeend",'<div class="legend">'+names.map((n,i)=>`<span><i style="background:var(--s${i+1})"></i>${n}</span>`).join("")+"</div>")}
function frame(box,W,H,lo,hi,m){const svg=el("svg",{viewBox:`0 0 ${W} ${H}`,role:"img"});box.appendChild(svg);
 const y=v=>m.t+(hi-v)/(hi-lo)*(H-m.t-m.b);
 const raw=(hi-lo)/5,mag=Math.pow(10,Math.floor(Math.log10(raw))),step=[1,2,5,10].map(k=>k*mag).find(s=>s>=raw);
 for(let v=Math.ceil(lo/step)*step;v<=hi+1e-9;v+=step){el("line",{x1:m.l,x2:W-m.r,y1:y(v),y2:y(v),stroke:"var(--grid)"},svg);
  el("text",{x:m.l-6,y:y(v)+4,"text-anchor":"end"},svg).textContent=+v.toFixed(2)}
 return {svg,y}}
// Dot chart: categories on x, several measures per category.
function dots(box,cats,series,connect){legend(box,series.map(s=>s.name));const W=1040,H=260,m={l:40,r:12,t:12,b:28};
 const all=series.flatMap(s=>s.values).filter(v=>v!=null);const {svg,y}=frame(box,W,H,Math.floor(Math.min(...all)-.5),Math.ceil(Math.max(...all)+.5),m);
 const step=(W-m.l-m.r)/cats.length,x=i=>m.l+step*(i+.5);
 cats.forEach((c,i)=>el("text",{x:x(i),y:H-8,"text-anchor":"middle"},svg).textContent=c);
 series.forEach((s,k)=>{const col=`var(--s${k+1})`,off=connect?0:(k-(series.length-1)/2)*11;
  if(connect){const pts=s.values.map((v,i)=>v==null?null:[x(i),y(v)]).filter(Boolean);
   el("polyline",{points:pts.join(" "),fill:"none",stroke:col,"stroke-width":2},svg)}
  s.values.forEach((v,i)=>{if(v!=null)el("circle",{cx:x(i)+off,cy:y(v),r:4.5,fill:col,stroke:"var(--surface)","stroke-width":2},svg)})});
 cats.forEach((c,i)=>{const hit=el("rect",{x:x(i)-step/2,y:m.t,width:step,height:H-m.t-m.b,fill:"transparent"},svg);
  hover(hit,c+"\n"+series.map(s=>s.name+": "+fmt(s.values[i])).join("\n"))})}
const mains=D.runs.filter(r=>r.main);
const metric=(r,k)=>r.evals[k]?r.evals[k].miou:null;
dots($("chart-progress"),mains.map(r=>r.label),[
 {name:"Test BDD",values:mains.map(r=>metric(r,"test"))},
 {name:"Test BDD · Flip",values:mains.map(r=>metric(r,"test_tta"))},
 {name:"Mini-val",values:mains.map(r=>metric(r,"minival"))}],true);
dots($("chart-tta"),mains.map(r=>r.label),["test","test_tta","test_ms_tta"].map(k=>({name:D.evalLabel[k],values:mains.map(r=>metric(r,k))})),false);
// Grouped bars from a zero baseline.
(function(){const box=$("chart-shift"),vs=Object.keys(D.shifts),groups=[["sang","Sáng"],["chieu","Chiều"],["toi","Tối"]];
 legend(box,groups.map(g=>g[1]));const W=1040,H=260,m={l:40,r:12,t:18,b:28};const {svg,y}=frame(box,W,H,0,80,m);
 const step=(W-m.l-m.r)/vs.length;
 vs.forEach((v,i)=>{const mid=m.l+step*(i+.5);el("text",{x:mid,y:H-8,"text-anchor":"middle"},svg).textContent=v;
  groups.forEach(([key,name],k)=>{const val=D.shifts[v].test_bn1[key],bx=mid-49+k*34,top=y(val),base=y(0);
   const p=el("path",{d:`M${bx},${base}V${top+4}q0,-4 4,-4h22q4,0 4,4V${base}Z`,fill:`var(--s${k+1})`},svg);
   el("text",{x:bx+15,y:top-4,"text-anchor":"middle"},svg).textContent=fmt(val,1);
   hover(p,`${v} · ${name}\nmIoU ${fmt(val)}`)})})})();
function fill(sel,items,value){sel.innerHTML=items.map(([v,t])=>`<option value="${v}">${t}</option>`).join("");if(value!=null)sel.value=value}
// Per-class table.
const zeroRun={label:"Zero-shot",evals:D.zero};
const withCls=key=>[zeroRun,...D.runs].filter(r=>r.evals[key]&&r.evals[key].cls);
fill($("c-eval"),Object.entries(D.evalLabel).filter(([k])=>withCls(k).length),"test");
function classOptions(){const list=withCls($("c-eval").value).map(r=>[r.label,r.label]),names=list.map(x=>x[0]);
 const a=$("c-run").value||"v8 S1",b=$("c-base").value||"v6 S2";
 fill($("c-run"),list,names.includes(a)?a:names.at(-1));fill($("c-base"),list,names.includes(b)?b:names[0])}
function classTable(){const k=$("c-eval").value,all=withCls(k),r=all.find(x=>x.label===$("c-run").value),b=all.find(x=>x.label===$("c-base").value);
 let rows=D.classes.map((c,i)=>({c,v:r.evals[k].cls[i],b:b.evals[k].cls[i]}));rows.forEach(x=>x.d=x.v-x.b);
 const s=$("c-sort").value;if(s==="asc")rows.sort((x,y)=>x.v-y.v);if(s==="desc")rows.sort((x,y)=>y.v-x.v);if(s==="delta")rows.sort((x,y)=>y.d-x.d);
 $("class-table").innerHTML=`<table><thead><tr><th class="l">Lớp</th><th>${r.label}</th><th>${b.label}</th><th>Chênh lệch</th><th class="l">IoU của ${r.label}</th></tr></thead><tbody>`+
  rows.map(x=>`<tr><td class="l">${x.c}</td><td>${fmt(x.v)}</td><td>${fmt(x.b)}</td><td class="${x.d>0.005?"up":x.d<-0.005?"down":""}">${sign(x.d)}</td><td class="barcell"><span class="bar" style="width:${x.v}%"></span></td></tr>`).join("")+
  `<tr class="pick"><td class="l">mIoU</td><td>${fmt(r.evals[k].miou)}</td><td>${fmt(b.evals[k].miou)}</td><td>${sign(r.evals[k].miou-b.evals[k].miou)}</td><td></td></tr></tbody></table>`}
function saveCsv(name,rows){const a=document.createElement("a");
 a.href=URL.createObjectURL(new Blob(["\ufeff"+rows.map(r=>r.join(",")).join("\n")],{type:"text/csv"}));
 a.download=name;a.click();URL.revokeObjectURL(a.href)}
$("c-csv").onclick=()=>{const k=$("c-eval").value,r=$("c-run").value,b=$("c-base").value;
 const rows=[...$("class-table").querySelectorAll("tbody tr")].map(tr=>[...tr.cells].slice(0,4).map(c=>c.textContent.replace(",",".").replace("−","-")));
 saveCsv(`iou_${k}_${r}_vs_${b}.csv`.replaceAll(" ","_"),[["class",r,b,"delta"],...rows])};
$("c-eval").onchange=()=>{classOptions();classTable()};["c-run","c-base","c-sort"].forEach(i=>$(i).onchange=classTable);
classOptions();classTable();
// Confusion matrix: one hue, opacity encodes magnitude.
function matrix(){const M=D.matrix[$("m-run").value];
 $("matrix").innerHTML='<table class="matrix"><thead><tr><th></th>'+D.classes.map(c=>`<th class="col">${c}</th>`).join("")+"</tr></thead><tbody>"+
  M.map((row,i)=>`<tr><th class="l">${D.classes[i]}</th>`+row.map((v,j)=>`<td title="${D.classes[i]} → ${D.classes[j]}: ${fmt(v)}%" style="background:color-mix(in srgb,var(--s1) ${Math.round(Math.sqrt(v/100)*75)}%,transparent)">${v>=1?Math.round(v):""}</td>`).join("")+"</tr>").join("")+"</tbody></table>"}
fill($("m-run"),Object.keys(D.matrix).map(k=>[k,k]));$("m-run").onchange=matrix;matrix();
// Learning curves.
function lines(box,series,key){box.innerHTML="";const W=520,H=260,m={l:40,r:10,t:10,b:28};
 const pts=series.flatMap(s=>s.log[key]);if(!pts.length){box.textContent="Không có dữ liệu.";return}
 const ys=pts.map(p=>p[1]),xmax=Math.max(...pts.map(p=>p[0]));let lo=Math.min(...ys),hi=Math.max(...ys);const pad=(hi-lo)*.08||1;
 const {svg,y}=frame(box,W,H,Math.max(0,lo-pad),hi+pad,m),x=v=>m.l+v/xmax*(W-m.l-m.r);
 [0,.5,1].forEach(f=>el("text",{x:x(xmax*f),y:H-8,"text-anchor":f===0?"start":f===1?"end":"middle"},svg).textContent=Math.round(xmax*f));
 series.forEach(s=>{const col=`var(--s${s.k})`;el("polyline",{points:s.log[key].map(p=>[x(p[0]),y(p[1])]).join(" "),fill:"none",stroke:col,"stroke-width":key==="mv"?2:1.5},svg);
  if(key==="mv")s.log.mv.forEach(p=>el("circle",{cx:x(p[0]),cy:y(p[1]),r:3,fill:col},svg))});
 const cross=el("line",{y1:m.t,y2:H-m.b,stroke:"var(--axis)",visibility:"hidden"},svg);
 const hit=el("rect",{x:m.l,y:m.t,width:W-m.l-m.r,height:H-m.t-m.b,fill:"transparent"},svg);
 hover(hit,ev=>{const box=svg.getBoundingClientRect(),it=((ev.clientX-box.left)/box.width*W-m.l)/(W-m.l-m.r)*xmax;
  cross.setAttribute("x1",x(it));cross.setAttribute("x2",x(it));cross.setAttribute("visibility","visible");
  return series.map(s=>{const p=s.log[key].reduce((a,b)=>Math.abs(b[0]-it)<Math.abs(a[0]-it)?b:a);return `${s.label}: ${fmt(p[1],key==="mv"?2:3)} (bước ${p[0]})`}).join("\n")});
 hit.addEventListener("mouseleave",()=>cross.setAttribute("visibility","hidden"))}
// At most three series per group so hues stay distinct.
const GROUPS={"Stage 1 · v6, v7, v8":["v6 S1","v7 S1","v8 S1"],"Stage 1 · v3, v4, v5":["v3 S1","v4 S1","v5 S1"],
 "Stage 1 · v0, v1, v2":["v0 light_crop S1","v1 light_crop S1","v2 S1"],"Stage 2 · v6, v7, v8":["v6 S2","v7 S2","v8 S2"],
 "Stage 2 · v3, v4, v5":["v3 S2","v4 S2","v5 S2"],"Stage 2 · v1, v2":["v1 control S2","v2 S2"],"Control v0, v1":["v0 control S1","v1 control S1"]};
for(const r of D.runs)GROUPS["Riêng · "+r.label]=[r.label];
fill($("l-group"),Object.keys(GROUPS).map(k=>[k,k]));
function curves(){const series=GROUPS[$("l-group").value].map((n,i)=>{const r=D.runs.find(x=>x.label===n);return r&&r.log?{label:n,log:r.log,k:i+1}:null}).filter(Boolean);
 $("l-legend").innerHTML=series.map(s=>`<span><i style="background:var(--s${s.k})"></i>${s.label}</span>`).join("");
 lines($("chart-mv"),series,"mv");lines($("chart-loss"),series,"loss")}
$("l-group").onchange=curves;curves();
$("b-theme").onclick=()=>{const root=document.documentElement,dark=root.dataset.theme?root.dataset.theme==="dark":matchMedia("(prefers-color-scheme:dark)").matches;root.dataset.theme=dark?"light":"dark"};
$("b-print").onclick=()=>print();
addEventListener("beforeprint",()=>document.querySelectorAll("details").forEach(d=>d.open=true));
$("b-csv").onclick=()=>{const rows=[["run","eval","miou",...D.classes]];
 for(const r of [zeroRun,...D.runs])for(const k in r.evals){const e=r.evals[k];rows.push([r.label,k,e.miou??"",...(e.cls||D.classes.map(()=>""))])}
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob(["﻿"+rows.map(r=>r.join(",")).join("\n")],{type:"text/csv"}));
 a.download="segformer_b0_v0_v8.csv";a.click();URL.revokeObjectURL(a.href)};
</script>
</body>
</html>
"""

if __name__ == "__main__":
    build()
