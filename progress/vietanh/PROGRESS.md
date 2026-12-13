# Tiến độ Nguyễn Việt Anh (`VANH` · Nhánh `vanh` · `SegFormer-B0`)

## 2026-12-13 — v8 (BLV), báo cáo tổng hợp và đẩy nhánh `vanh`

- Đã làm:
  - Thêm Balancing Logit Variation (`src/`, config, notebook v8, `tests/test_v8.py`), train v8 Stage 1 26 epoch và Stage 2 5 epoch.
  - Viết [MODEL_REPORT.html](MODEL_REPORT.html), [SUMMARY.md](SUMMARY.md), script `scripts/build_model_report.py`; tính mIoU gộp BDD100K test + BN1.
  - Đẩy báo cáo và file số liệu v0–v8 lên `origin/vanh`; gộp [train_history.csv](train_history.csv) và `runs/` theo mẫu nhóm.
  - Đồng bộ thư mục với Nam và Phú: `results/<run_name>/`, `results/leaderboard.csv`.
  - Chấm thêm 217 ảnh bonus val để chọn checkpoint theo cùng kiểu tiêu chí với nhóm.
- Kết quả / số liệu:
  - Chọn **v8 Stage 1**: trung bình mini-val và bonus val 55,69 (v6 S2: 55,21); gộp 717 ảnh 58,84 (58,44).
  - v8 Stage 1: mini-val 53,25% (v6 S2: 52,83%), test BDD 59,26%, MS-Flip 60,22%. v8 Stage 2: mini-val 53,23%, test 59,66%.
  - BDD test cao nhất quan sát được vẫn là v6 Stage 2: 60,11% thường, 60,39% Flip, 60,90% MS-Flip.
  - Gộp 1.996 ảnh (thường / Flip): v6 S2 59,72 / 60,04; v8 S1 59,47 / 59,95.
  - Phát hiện `metrics_test_bn1.json` của v4 thực chất là test BDD, nên số BN1 56,31 / 56,93 của v4 không dùng được.
- Vướng mắc / cần team quyết: cần đưa `best.pt` lên Drive chung; chưa rõ số ảnh AI gen trong nhóm `add_`.
- Việc tiếp theo: leader gộp vào `main`, sau đó dọn nhánh `vanh`.

## 2026-12-12 — v5, v6, v7

- Đã làm:
  - v5: EMA, base_short 720, RareCrop mới, Stage 2 CE + Lovász. v6: cân lại RareCrop, Stage 2 CE + Dice. v7: thêm OHEM ở Stage 1.
  - Thêm đo mIoU theo ba ca sáng/chiều/tối và viết [FINETUNE_REPORT.md](FINETUNE_REPORT.md).
- Kết quả / số liệu:
  - Test BDD thường / MS-Flip: v5 S2 59,68 / 60,82; v6 S2 60,11 / 60,90; v7 S2 59,81 / 60,62.
  - BN1 thường: v5 56,88; v6 56,94; v7 56,66. Ảnh tối kém hơn chiều khoảng 22 điểm.
- Vướng mắc / cần team quyết: —
- Việc tiếp theo: —

## 2026-12-12 — Bảng so sánh `data_v0` → `data_v1` → `data_v2` → `v4` → `v5` (`SegFormer-B0`)

- **Split đánh giá cố định**: `minival` (500 ảnh) chọn `best.pt`; `test` (1.000 ảnh BDD100K `seg/val`) và `vis_ids` (24 ảnh) giữ nguyên tuyệt đối ở mọi mốc.
- **Các phiên bản dữ liệu**:
  - `data_v0`: 6.500 ảnh BDD100K gốc (`splits/train.txt`).
  - `data_v1`: 6.500 gốc + 2.400 ảnh ngoài lọc lớp yếu (`ACDC` 600 + `NightCity` 1.000 + `Mapillary` 800) = **8.900 ảnh** (`splits/train_v1.txt`).
  - `data_v2`: `data_v1` + 150 ảnh Active Learning + SAM (`BDD100K 100K`, 45 ảnh `train`) + 179 ảnh lọc sạch từ `bdd_enrich_seg` (`140 iddaw + 39 nightcity` mới) = **9.229 ảnh**.
  - **V4, v5, v6 và v7 dùng chung bộ train Stage 1 `data_final_bn1` gồm 8.017 ảnh** (6.500 ảnh BDD100K gốc + 1.517 ảnh bonus final từ `m33-data-bn-fn1/train`). Bộ bonus final đã qua QC, được nhóm tổng hợp từ các nguồn Việt Anh đã thu thập và thử nghiệm ở v1–v3 cùng các nguồn do các thành viên khác tìm được. Stage 2 của cả bốn phiên bản tiếp tục thích nghi trên 6.500 ảnh BDD100K gốc.

### 1. Bảng so sánh tổng hợp qua các lần cải tiến (`SegFormer-B0`)

| Mốc thí nghiệm | Dữ liệu train | Cải tiến / Thay đổi chính so với mốc trước | mIoU `minival` | mIoU `test` | mIoU `test` (TTA) | Pixel mAP `test` | Δ `test` vs Zero-shot |
|---|---|---|---|---:|---:|---:|---:|
| **0. Baseline Zero-shot** | — | Checkpoint `segformer-b0-finetuned-cityscapes` gốc | 36,95% | 44,31% | — | 59,35% | 0,00 |
| **1. `data_v0` (8.000 bước)** | `data_v0` (6.500) | Fine-tune CE cơ bản (Colab, 8.000 iter, Linear LR) | 49,83% | 56,92% | — | — | +12,61 |
| **2. `data_v0` (10 epoch)** | `data_v0` (6.500) | Thêm `light_crop` (50% ưu tiên pixel `traffic light`) | 50,16% | — | — | — | — |
| **3. `data_v0` (20 epoch)** | `data_v0` (6.500) | Kéo dài lịch train lên 20 epoch (`light_crop` vượt `control` 50,41%) | 50,68% | 57,34% | 57,88% | 73,95% | +13,03 |
| **4. `data_v1` · Stage 1 (20e)** | `data_v1` (8.900) | **+2.400 ảnh ngoài lọc lớp yếu & ban đêm/mưa**, `light_crop` | 50,93% | 57,77% | 58,91% | 74,23% | +13,46 |
| **5. `data_v1` + Stage 2 Adapt (4e)** | `data_v1` → `data_v0` | **+ Fine-tune giai đoạn 2** (4 epoch LR thấp `1.5e-5` trên BDD100K gốc để kéo phân bố về miền đích) | **51,13%** | **57,96%** | **59,17%** | **74,63%** | **+13,64** |
| **6. `v2` Tuned Stage 1 (`CE+Dice`)** | `data_v1` (8.900) | **Loss `0.75 CE + 0.25 Soft Dice`**, `head_lr_mult=4`, `Cosine` LR, `rare_crop`, train `640×640` / eval `720p` | **54,37%** | 59,25% | 59,81% | 75,54% | +14,94 |
| **7. `v2` Tuned + Stage 2 Adapt (10e)** | `data_v1` → `data_v0` | Fine-tune tiếp 10 epoch trên BDD100K gốc (`CE+Dice`, `1.5e-5`, `Cosine`) | 53,85% | 59,25% | 59,75% | 75,78% | +14,94 |
| **8. `data_v2` Stage 1 (`train_v3`)** | `data_v2` (9.229) | **+150 ảnh AL/SAM (`100K`) + 179 ảnh `bdd_enrich_seg`** (`CE+Dice`, `Cosine`, `RareCrop`, `720p`) | 53,06% | 58,58% | 59,02% | 75,71% | +14,27 |
| **9. `data_v2` + Stage 2 Adapt (10e)** | `data_v2` → `data_v0` | **Thích nghi miền 10 epoch trên BDD100K gốc** từ checkpoint `data_v2` Stage 1 | 53,62% | 59,53% | 60,10% | **76,36%** | +15,21 |
| **10. `data_final_bn1` Stage 1 (`train_v4_final`)** | `data_final_bn1` (8.017) | **Bộ bonus final sạch `m33-data-bn-fn1/train` (+1.517 ảnh)** (`CE+Dice`, `Cosine`, `RareCrop`, `720p`, 20e) | 52,32% | 59,54% | 59,80% | 75,72% | +15,22 |
| **11. `data_final_bn1` + Stage 2 Adapt (10e)** | `data_final_bn1` → `data_v0` | **Thích nghi miền 10 epoch trên BDD100K gốc** từ `train_v4_final` Stage 1 (`56,31 ms` / `17,76 FPS`) | 52,51% | **59,80%** | **60,11%** | 76,10% | **+15,49** |
| **12. `v5` Stage 1 (`train_v5_fn`, 26e)** | `data_final_bn1` (8.017) | **+ EMA `0.999`, `base_short=720`, Rare-crop v5 (bỏ `train`, ưu tiên `wall/truck/rider/pole`)**, 26e | 52,55% | 59,75% | 59,99% | 76,20% | +15,44 |
| **13. `v5` Stage 2 (+ Adapt 4e `CE+Lovász`)** | `data_final_bn1` → `data_v0` | **+ Adapt 4e `0.5 CE + 0.5 Lovász` + EMA** · **MS-Flip TTA `60,82%`** (`77,60%` mAP) · `bn1/test` (996 ảnh): **`56,88%`** (`57,29%` TTA) | **52,60%** | 59,68% | 60,03% | 76,31% | +15,37 |

- **Đối chiếu mở rộng (Multi-scale Flip TTA `0.75/1.0/1.25/1.5` trên 1.000 ảnh BDD100K & 996 ảnh `m33-data-bn-fn1/test`):**
  - `v4` Stage 2: BDD100K MS-TTA **`60,57%`** (`77,38%` mAP) · `bn1/test` **`56,31%`** (`56,93%` TTA).
  - `v5` Stage 2: BDD100K MS-TTA **`60,82%`** (`77,60%` mAP, **+0,25 vs v4**) · `bn1/test` **`56,88%`** (`57,29%` TTA, **+0,57 plain / +0,36 TTA vs v4**).

- **Benchmark tốc độ & tài nguyên** (`Tesla T4`, FP16, batch 1, `3,72M` params, `best.pt` `14,3 MB`):
  - Cấu hình `512×910 → 720×1280` (`v0` / `v1`): thường **`20,48 ms`** (`48,82 FPS`, `0,40 GB` VRAM); Flip TTA **`40,64 ms`** (`24,61 FPS`, `0,41 GB` VRAM).
  - Cấu hình `720×1280` (`v2` / `v3`): thường **`56,55 ms`** (`17,69 FPS`, `0,76 GB` VRAM); Flip TTA **`113,80 ms`** (`8,79 FPS`, `0,78 GB` VRAM).

### 2. Bảng so sánh IoU 19 lớp trên tập `test` (1.000 ảnh BDD100K)

| Lớp (`trainId`) | Nhóm | `data_v0` (20e) | `data_v1 + Adapt` | `data_v2` S2 (`train_v3`) | `data_final_bn1` S2 (`train_v4`) | Δ (`v4` vs `v0`) | Ghi chú cải tiến |
|---|---|---:|---:|---:|---:|---:|---|
| `pole` (5) | Lớp nhỏ | 38,78% | 39,49% | **49,90%** | 49,10% | **+10,32** | Giữ mức cao trên 49% |
| `traffic light` (6) | Lớp nhỏ | 44,80% | 44,34% | **55,23%** | 53,87% | **+9,07** | Tăng mạnh nhờ `720p` + `RareCrop` |
| `traffic sign` (7) | Lớp nhỏ | 43,78% | 41,82% | 51,76% | **51,77%** | **+7,99** | Cao nhất ở `train_v4_final` |
| `bicycle` (18) | Lớp yếu | 51,77% | 53,68% | 50,80% | **57,80%** | **+6,03** | Tăng vọt +7,00 điểm so với `data_v2` |
| `motorcycle` (17) | Lớp yếu | 46,14% | 50,42% | 50,61% | **51,97%** | **+5,83** | Cao nhất ở `train_v4_final` |
| `person` (11) | Trung bình | 59,47% | 59,38% | 63,70% | **63,96%** | **+4,49** | Cao nhất ở `train_v4_final` |
| `rider` (12) | Lớp yếu | 44,84% | **49,12%** | 48,61% | 48,45% | **+3,61** | Ổn định quanh 48,5–49% |
| `terrain` (9) | Lớp yếu | 46,72% | 46,79% | **49,34%** | 48,83% | **+2,11** | Ổn định |
| `building` (2) | Nền lớn | 83,77% | 83,93% | 84,86% | **85,17%** | **+1,40** | Cao nhất ở `train_v4_final` |
| `vegetation` (8) | Nền lớn | 85,24% | 85,34% | 86,44% | **86,52%** | **+1,28** | Cao nhất ở `train_v4_final` |
| `fence` (4) | Lớp yếu | 48,67% | 48,33% | 48,28% | **49,25%** | **+0,58** | Cao nhất ở `train_v4_final` |
| `sky` (10) | Nền lớn | 95,12% | 95,14% | 95,37% | **95,49%** | **+0,37** | Cao nhất ở `train_v4_final` |
| `car` (13) | Nền lớn | 87,36% | 87,43% | **87,44%** | 87,33% | -0,03 | Ổn định |
| `bus` (15) | Lớp yếu | 73,65% | 75,06% | **76,04%** | 72,98% | -0,67 | — |
| `road` (0) | Nền lớn | **93,76%** | 93,59% | 92,81% | 92,76% | -1,00 | — |
| `truck` (14) | Trung bình | 47,00% | **48,44%** | 45,89% | 45,75% | -1,25 | — |
| `wall` (3) | Lớp yếu | 36,79% | **37,12%** | 34,50% | 35,30% | -1,49 | Cải thiện +0,80 so với `data_v2` |
| `sidewalk` (1) | Trung bình | **61,85%** | 61,73% | 59,41% | 59,89% | -1,96 | Cải thiện +0,48 so với `data_v2` |
| `train` (16) | Cực hiếm | 0,00% | 0,00% | 0,00% | 0,00% | 0,00 | Edge case cực hiếm trên BDD100K |
| **Trung bình (`mIoU`)** | **19 lớp** | **57,34%** | **57,96%** | **59,53%** | **59,80%** | **+2,46** | **Kỷ lục B0 · Flip TTA `60,11%` (+2,23 vs `v0`)** |

## 2026-12-11 — v4 trên Bonus Final

- Đã làm:
  - Notebook `kaggle_train_final_bn1.ipynb`: 8.017 ảnh = 6.500 gốc + 1.517 Bonus Final.
  - Thêm multi-scale TTA, `--data-override` và script phân tích ma trận nhầm lẫn.
- Kết quả / số liệu:
  - v4 Stage 2: mini-val 52,51%, test BDD 59,80%, Flip 60,11%.
- Vướng mắc / cần team quyết: —
- Việc tiếp theo: —

## 2026-12-10 — QC dữ liệu bonus phần sáng

- Đã làm:
  - Kiểm tra 913 cặp ảnh–mask trong `data_bonus/sang/`, xem [QC_DATA_BONUS_SANG.md](QC_DATA_BONUS_SANG.md).
- Kết quả / số liệu:
  - Giữ 844 ảnh, loại 69 cặp `bdd_uuid` pre-label AL + SAM bị lỗi nhãn.
- Vướng mắc / cần team quyết: —
- Việc tiếp theo: —

## 2026-12-09 — v3 với Active Learning + SAM

- Đã làm:
  - Viết query Active Learning trên BDD100K 100K, pre-label và tinh chỉnh mask bằng SAM; lọc 179 ảnh `bdd_enrich_seg`.
  - Train v3 trên data_v2 (9.229 ảnh); ghi kết quả v2 vào bảng so sánh.
  - Chuẩn bị `data_v3` và notebook synth (10.149 ảnh); chưa có run nào dùng bộ này.
- Kết quả / số liệu:
  - v3 Stage 1: test 58,58%. Stage 2: test 59,53%, Flip 60,10%.
- Vướng mắc / cần team quyết: —
- Việc tiếp theo: —

## 2026-12-08 — v0, v1, v2

- Đã làm:
  - Train v0 20 epoch (control và light_crop).
  - Lập phương án data_v1 (8.900 ảnh: thêm ACDC, NightCity, Mapillary), train v1 hai giai đoạn.
  - Train v2: CE + Dice, cosine, RareCrop, eval 720p (ngày theo log run).
- Kết quả / số liệu:
  - Test BDD thường / Flip: v0 light_crop 57,34 / 57,88; v1 adapt 57,96 / 59,17; v2 S2 59,25 / 59,75.
- Vướng mắc / cần team quyết: —
- Việc tiếp theo: —

## 2026-12-07 — Thiết lập cơ sở nhánh `vanh`

- Nhánh `vanh`, owner `VANH`, model SegFormer-B0 Cityscapes, dữ liệu `data_v0`.
- Dùng 4 danh sách split cố định của nhóm: `train` (6.500), `minival` (500), `test` (1.000) và `vis_ids` (24).
- Bước 6B ghi lịch sử và log từng run trong `progress/vietanh/` ở thư mục artifact. Bước 8 bổ sung kết quả test, pixel mAP theo histogram 1.000 bin, benchmark FP16 batch 1 và điểm flip TTA khi bật. Bước 10 đóng gói báo cáo.
- CE thường và CE crop ưu tiên đèn đạt `49,72%` và `50,16%` mIoU minival trong lần thử 10 epoch trên Kaggle; mốc CE 8.000 bước ban đầu đạt `56,92%` mIoU test so với B0 zero-shot `44,31%`.

## 2026-12-06 — Chẩn đoán lỗi và đổi môi trường train

- Đã làm:
  - Chẩn đoán lỗi trên mini-val, so sánh crop ưu tiên đèn giao thông, đặt lịch train theo epoch.
  - Thử chuyển quy trình sang Kaggle, khôi phục checkpoint từ Output; đọc code từ Drive để chạy repo private.
- Kết quả / số liệu:
  - Pilot 10 epoch CE thường / CE crop đèn: 49,72 / 50,16 mini-val † (chỉ có trong ghi chép, chưa có artifact).
- Vướng mắc / cần team quyết: —
- Việc tiếp theo: —

## 2026-12-04 — Luồng chạy Colab

- Đã làm:
  - Hiển thị tiến độ train, bảng mini-val và test ngay trong Colab; thêm cấu hình chạy RTX 4050 local.
- Kết quả / số liệu:
  - Không có run mới được ghi nhận trong repo cho ngày này.
- Vướng mắc / cần team quyết: —
- Việc tiếp theo: —

## 2026-12-03 — Dựng dự án

- Đã làm:
  - Tạo cấu trúc repo, pipeline fine-tune SegFormer-B0 trên Colab, chuyển sang ảnh và mask gốc BDD100K.
  - Phân tích dữ liệu trước khi thử loss có trọng số; thêm run so sánh learning rate backbone.
- Kết quả / số liệu:
  - Nội dung theo lịch sử commit; không có artifact kết quả cho ngày này.
- Vướng mắc / cần team quyết: —
- Việc tiếp theo: —
