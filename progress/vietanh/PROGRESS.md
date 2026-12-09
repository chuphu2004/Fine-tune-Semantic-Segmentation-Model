# Tiến độ Nguyễn Việt Anh (`VANH` · Nhánh `vanh` · `SegFormer-B0`)

## 2026-12-09 — Tổng hợp so sánh `data_v0` → `data_v1` → `data_v2` (`SegFormer-B0`)

- **Split đánh giá cố định**: `minival` (500 ảnh) chọn `best.pt`; `test` (1.000 ảnh BDD100K `seg/val`) và `vis_ids` (24 ảnh) giữ nguyên tuyệt đối ở mọi mốc.
- **Các phiên bản dữ liệu**:
  - `data_v0`: 6.500 ảnh BDD100K gốc (`splits/train.txt`).
  - `data_v1`: 6.500 gốc + 2.400 ảnh ngoài lọc lớp yếu (`ACDC` 600 + `NightCity` 1.000 + `Mapillary` 800) = **8.900 ảnh** (`splits/train_v1.txt`).
  - `data_v2`: `data_v1` + 150 ảnh Active Learning + SAM (`BDD100K 100K`, 45 ảnh `train`) + 179 ảnh lọc sạch từ `bdd_enrich_seg` (`140 iddaw + 39 nightcity` mới) = **9.229 ảnh**.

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
| **9. `data_v2` + Stage 2 Adapt (10e)** | `data_v2` → `data_v0` | **Thích nghi miền 10 epoch trên BDD100K gốc** từ checkpoint `data_v2` Stage 1 | 53,62% | **59,53%** | **60,10%** | **76,36%** | **+15,21** |

- **Benchmark tốc độ & tài nguyên** (`Tesla T4`, FP16, batch 1, `3,72M` params, `best.pt` `14,3 MB`):
  - Cấu hình `512×910 → 720×1280` (`v0` / `v1`): thường **`20,48 ms`** (`48,82 FPS`, `0,40 GB` VRAM); Flip TTA **`40,64 ms`** (`24,61 FPS`, `0,41 GB` VRAM).
  - Cấu hình `720×1280` (`v2` / `v3`): thường **`56,55 ms`** (`17,69 FPS`, `0,76 GB` VRAM); Flip TTA **`113,80 ms`** (`8,79 FPS`, `0,78 GB` VRAM).

### 2. Bảng so sánh IoU 19 lớp trên tập `test` (1.000 ảnh BDD100K)

| Lớp (`trainId`) | Nhóm | `data_v0` (20e `light_crop`) | `data_v1 + Adapt` (4e) | `v2` trên `data_v1` (S1) | `data_v2` Stage 2 (`train_v3`) | Δ (`data_v2` vs `v0`) | Ghi chú cải tiến |
|---|---|---:|---:|---:|---:|---:|---|
| `pole` (5) | Lớp nhỏ | 38,78% | 39,49% | 48,65% | **49,90%** | **+11,12** | Cao nhất ở `data_v2` (+11,12 điểm %) |
| `traffic light` (6) | Lớp nhỏ | 44,80% | 44,34% | 54,54% | **55,23%** | **+10,43** | Cao nhất ở `data_v2` |
| `traffic sign` (7) | Lớp nhỏ | 43,78% | 41,82% | 47,99% | **51,76%** | **+7,98** | Vượt mốc 51% nhờ AL + Stage 2 Adapt |
| `motorcycle` (17) | Lớp yếu | 46,14% | 50,42% | 49,72% | **50,61%** | **+4,47** | `v2` S2 trên `v1` từng chạm `52,97%` |
| `person` (11) | Trung bình | 59,47% | 59,38% | 63,24% | **63,70%** | **+4,23** | Cao nhất ở `data_v2` |
| `rider` (12) | Lớp yếu | 44,84% | **49,12%** | 48,79% | 48,61% | **+3,77** | Stage 2 kéo hồi từ 39,26% lên 48,61% |
| `terrain` (9) | Lớp yếu | 46,72% | 46,79% | **49,35%** | 49,34% | **+2,62** | Giữ mức cao ổn định |
| `bus` (15) | Lớp yếu | 73,65% | 75,06% | 75,57% | **76,04%** | **+2,39** | Stage 1 `data_v2` đạt `76,55%` |
| `building` (2) | Nền lớn | 83,77% | 83,93% | **84,87%** | 84,86% | **+1,09** | Ổn định |
| `vegetation` (8) | Nền lớn | 85,24% | 85,34% | 86,29% | **86,44%** | **+1,20** | Ổn định |
| `sky` (10) | Nền lớn | 95,12% | 95,14% | **95,45%** | 95,37% | +0,25 | Ổn định |
| `car` (13) | Nền lớn | 87,36% | 87,43% | 87,14% | **87,44%** | +0,08 | Ổn định |
| `fence` (4) | Lớp yếu | **48,67%** | 48,33% | 46,96% | 48,28% | -0,39 | `data_v2` kéo hồi gần bằng `v0` |
| `road` (0) | Nền lớn | **93,76%** | 93,59% | 92,82% | 92,81% | -0,95 | — |
| `bicycle` (18) | Lớp yếu | 51,77% | 53,68% | **56,86%** | 50,80% | -0,97 | `v2` trên `data_v1` đạt đỉnh `56,86%` |
| `truck` (14) | Trung bình | 47,00% | **48,44%** | 44,98% | 45,89% | -1,11 | — |
| `wall` (3) | Lớp yếu | 36,79% | **37,12%** | 32,77% | 34,50% | -2,29 | Stage 2 kéo hồi từ 33,58% lên 34,50% |
| `sidewalk` (1) | Trung bình | **61,85%** | 61,73% | 59,77% | 59,41% | -2,44 | — |
| `train` (16) | Cực hiếm | 0,00% | 0,00% | 0,00% | 0,00% | 0,00 | Chưa xuất hiện/chưa đủ mẫu khớp trên tập `test` |
| **Trung bình (`mIoU`)** | **19 lớp** | **57,34%** | **57,96%** | **59,25%** | **59,53%** | **+2,19** | **Flip TTA đạt `60,10%` (+2,22 vs `v0`)** |

---

## 2026-12-07 — Thiết lập cơ sở nhánh `vanh`

- Nhánh `vanh`, owner `VANH`, model SegFormer-B0 Cityscapes, dữ liệu `data_v0`.
- Dùng 4 danh sách split cố định của nhóm: `train` (6.500), `minival` (500), `test` (1.000) và `vis_ids` (24).
- Bước 6B ghi lịch sử và log từng run trong `progress/vietanh/` ở thư mục artifact. Bước 8 bổ sung kết quả test, pixel mAP theo histogram 1.000 bin, benchmark FP16 batch 1 và điểm flip TTA khi bật. Bước 10 đóng gói báo cáo.
- CE thường và CE crop ưu tiên đèn đạt `49,72%` và `50,16%` mIoU minival trong lần thử 10 epoch trên Kaggle; mốc CE 8.000 bước ban đầu đạt `56,92%` mIoU test so với B0 zero-shot `44,31%`.
