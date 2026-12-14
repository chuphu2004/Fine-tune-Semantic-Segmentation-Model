#@title QC1211 · So sánh trên minival với best.pt, không huấn luyện
# Dán toàn bộ vào một ô mới sau ô Chuẩn bị ảnh và mask của notebook weighted QC1211.
# Kết quả chỉ in ra màn hình. Không ghi lên Drive hoặc chạy trên test.
TRY_FLIP = True  #@param {type:"boolean"}
TRY_640 = False  #@param {type:"boolean"}

def qc1211_minival():
    import json
    from pathlib import Path
    if not all(k in globals() for k in ("CODE_ROOT", "DRIVE_ROOT", "run")):
        raise RuntimeError("Chạy các ô cấu hình, thiết lập và chuẩn bị dữ liệu trước.")
    manifest = json.loads((Path(CODE_ROOT) / "dataset_manifest.json").read_text())
    if manifest["data_version"] != "bdd100k_bonus_fn1_qc_20261211":
        raise ValueError("Cần đúng ZIP qc1211.")
    run("-c", r'''
import sys, json, math
from pathlib import Path
import torch
from src.constants import CLASS_NAMES
from src.evaluate import eval_loader, predict
from src.metrics import confusion, summarize
from src.models import build_model
from src.utils import load_yaml

root = Path(sys.argv[1])
name = "segman_s__colab_t4__NAM__bonus_fn1__4h__weighted_qc1211_0449a1a1e2"
folder = root / "nam" / "results" / name
cfg = load_yaml(folder / "config.yaml")
ref = json.loads((folder / "metrics_minival.json").read_text())
assert cfg["run_name"] == name and cfg["hw"]["eval_short"] == 512
assert ref["n_images"] == 717 and ref["iter"] == 7000 and not ref["tta"]
# class_weight is a nonpersistent loss buffer, unused by predict_logits.
# Build for inference without reading or changing the shared training weights file.
model = build_model(dict(cfg["model"], loss="ce"))
best = torch.load(root / "checkpoints" / name / "best.pt", map_location="cpu", weights_only=True)
assert best["iter"] == ref["iter"]
model.load_state_dict(best["model"], strict=True)
del best
model.cuda().eval()
scores = {}

def adjustments():
    # Logit offsets are inference experiments, not new CE weights.
    for label, factors in [
        ("train_only", {"train": 0.5}),
        ("mild", {"train": 0.71, "bicycle": 0.80, "rider": 0.87}),
        ("moderate", {"train": 0.5, "bicycle": 0.625, "rider": 0.75}),
    ]:
        yield label, torch.tensor([math.log(factors.get(k, 1.0)) for k in CLASS_NAMES],
                                  device="cuda").view(1, -1, 1, 1)

@torch.no_grad()
def measure(short, flip=False):
    cfg["hw"]["eval_short"] = short
    if short > 512:
        cfg["hw"]["batch_size"] = 1
    loader = eval_loader(cfg, "minival")
    assert len(loader.dataset) == 717
    tag = str(short) + ("_flip" if flip else "_base")
    offsets = list(adjustments()) if tag == "512_base" else []
    matrices = {}
    for idx, (images, masks, _) in enumerate(loader):
        masks = masks.cuda(non_blocking=True)
        out = predict(model, images.cuda(non_blocking=True), masks.shape[-2:], cfg["hw"]["precision"], tta=flip)
        for variant, bias in [(tag, None)] + offsets:
            pred = (out if bias is None else out + bias).argmax(1)
            matrices[variant] = matrices.get(variant, 0) + confusion(pred, masks)
        if (idx + 1) % 100 == 0:
            print(tag, idx + 1, "/", len(loader), flush=True)
    for key, mat in matrices.items():
        scores[key] = summarize(mat.cpu().numpy())
        print(key, "mIoU %.3f%%" % (100 * scores[key]["miou"]), flush=True)

measure(512)
base = scores["512_base"]
if abs(base["miou"] - ref["miou"]) > 0.001 or any(
    abs(base["per_class"][k] - ref["per_class"][k]) > 0.005 for k in CLASS_NAMES
):
    raise RuntimeError("Kết quả gốc lệch quá 0,1 điểm mIoU hoặc 0,5 điểm IoU từng lớp. Kiểm tra dữ liệu và checkpoint.")
if sys.argv[2] == "True":
    measure(512, True)
if sys.argv[3] == "True":
    measure(640)
print("IoU (%) trên 717 ảnh minival")
print(f"{'class':15}" + "".join(f"{key:>13}" for key in scores))
for cls in CLASS_NAMES:
    print(f"{cls:15}" + "".join(f"{100*s['per_class'][cls]:13.2f}" for s in scores.values()))
print(f"{'mIoU':15}" + "".join(f"{100*s['miou']:13.3f}" for s in scores.values()))
print(f"{'Delta mIoU':15}" + "".join(f"{100*(s['miou']-base['miou']):+13.3f}" for s in scores.values()))
''', str(DRIVE_ROOT), str(TRY_FLIP), str(TRY_640))

qc1211_minival()
