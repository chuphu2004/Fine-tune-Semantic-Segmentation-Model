# Tiến độ Nguyễn Việt Anh (`VANH` · Nhánh `vanh` · `SegFormer-B0`)

## 2026-12-08 — Tổng hợp so sánh `data_v0` vs `data_v1` & Thiết lập Fine-tune `v2`

- **Split đánh giá cố định**: `minival` (500 ảnh) chọn `best.pt`; `test` (1.000 ảnh BDD100K `seg/val`) và `vis_ids` (24 ảnh) giữ nguyên tuyệt đối ở mọi mốc.
- **Tài liệu phương án mở rộng dữ liệu**: [DATA_EXPANSION_PLAN.md](DATA_EXPANSION_PLAN.md) (`data_v1`: 6.500 ảnh BDD100K gốc + 2.400 ảnh lọc lớp yếu từ `ACDC night/rain` 600 + `NightCity` 1.000 + `Mapillary Vistas` 800 = **8.900 ảnh** trong `splits/train_v1.txt`).

### 1. Bảng so sánh tổng hợp qua các lần cải tiến (`SegFormer-B0`)

| Mốc thí nghiệm | Dữ liệu train | Cải tiến / Thay đổi chính so với mốc trước | mIoU `minival` | mIoU `test` | mIoU `test` (TTA) | Pixel mAP `test` | Δ `test` vs Zero-shot |
|---|---|---|---|---:|---:|---:|---:|
| **0. Baseline Zero-shot** | — | Checkpoint `segformer-b0-finetuned-cityscapes` gốc | 36,95% | 44,31% | — | 59,35% | 0,00 |
| **1. `data_v0` (8.000 bước)** | `data_v0` (6.500) | Fine-tune CE cơ bản (Colab, 8.000 iter, Linear LR) | 49,83% | 56,92% | — | — | +12,61 |
| **2. `data_v0` (10 epoch)** | `data_v0` (6.500) | Thêm `light_crop` (50% ưu tiên pixel `traffic light`) | 50,16% | — | — | — | — |
| **3. `data_v0` (20 epoch)** | `data_v0` (6.500) | Kéo dài lịch train lên 20 epoch (`light_crop` vượt `control` 50,41%) | 50,68% | 57,34% | 57,88% | 73,95% | +13,03 |
| **4. `data_v1` · Stage 1 (20e)** | `data_v1` (8.900) | **+2.400 ảnh ngoài lọc lớp yếu & ban đêm/mưa**, `light_crop` | 50,93% | 57,77% | 58,91% | 74,23% | +13,46 |
| **5. `data_v1` + Stage 2 Adapt (4e)** | `data_v1` → `data_v0` | **+ Fine-tune giai đoạn 2** (4 epoch LR thấp `1.5e-5` trên BDD100K gốc để kéo phân bố về miền đích) | **51,13%** | **57,96%** | **59,17%** | **74,63%** | **+13,64** |
| **6. `v2` Tuned Stage 1 (`CE+Dice`)** | `data_v1` (8.900) | **Loss `0.75 CE + 0.25 Soft Dice`**, `head_lr_mult=4`, `Cosine` LR, `rare_crop`, train `640×640` / eval `720p` | **54,37%** | **59,25%** | **59,81%** | 75,54% | **+14,94** |
| **7. `v2` Tuned + Stage 2 Adapt (10e)** | `data_v1` → `data_v0` | Fine-tune tiếp 10 epoch trên BDD100K gốc (`CE+Dice`, `1.5e-5`, `Cosine`) | 53,85% | **59,25%** | 59,75% | **75,78%** | **+14,94** |

- **Benchmark tốc độ & tài nguyên** (`Tesla T4`, FP16, batch 1, `3,72M` params, `best.pt` `14,3 MB`):
  - Cấu hình `512×910 → 720×1280` (`v0` / `v1`): thường **`20,48 ms`** (`48,82 FPS`, `0,40 GB` VRAM); Flip TTA **`40,64 ms`** (`24,61 FPS`, `0,41 GB` VRAM).
  - Cấu hình `720×1280` (`v2` Stage 1): thường **`56,12 ms`** (`17,82 FPS`, `0,76 GB` VRAM); Flip TTA **`112,86 ms`** (`8,86 FPS`, `0,78 GB` VRAM).

### 2. Bảng so sánh IoU 19 lớp trên tập `test` (1.000 ảnh BDD100K)

| Lớp (`trainId`) | Nhóm | `data_v0` (20e `light_crop`) | `data_v1 + Adapt` (4e) | `v2` Stage 1 (`CE+Dice` 720p) | `v2` Stage 2 (`Adapt 10e`) | Δ (`v2 S1` vs `v0`) | Ghi chú cải tiến |
|---|---|---:|---:|---:|---:|---:|---|
| `pole` (5) | Lớp nhỏ | 38,78% | 39,49% | **48,65%** | **48,87%** | **+9,87** | Tăng vọt nhờ nâng eval `720p` + `CE+Dice` |
| `traffic light` (6) | Lớp nhỏ | 44,80% | 44,34% | **54,54%** | 54,18% | **+9,74** | Tăng gần 10 điểm % so với `v0` |
| `bicycle` (18) | Lớp yếu | 51,77% | 53,68% | **56,86%** | 55,12% | **+5,09** | Tăng mạnh nhờ `data_v1` + `rare_crop` + `720p` |
| `traffic sign` (7) | Lớp nhỏ | 43,78% | 41,82% | 47,99% | **50,12%** | **+4,21** | Hết tụt domain, Stage 2 kéo lên **+6,34** vs `v0` |
| `rider` (12) | Lớp yếu | 44,84% | **49,12%** | 48,79% | 49,03% | **+3,95** | Giữ mức tăng ~+4 điểm % ổn định |
| `person` (11) | Trung bình | 59,47% | 59,38% | **63,24%** | 62,86% | **+3,77** | Nâng `720p` + `CE+Dice` giúp rõ rệt |
| `motorcycle` (17) | Lớp yếu | 46,14% | 50,42% | 49,72% | **52,97%** | **+3,58** | Stage 2 kéo vọt lên **52,97%** (+6,83 vs `v0`) |
| `terrain` (9) | Lớp yếu | 46,72% | 46,79% | **49,35%** | 48,83% | **+2,63** | Tăng đều |
| `bus` (15) | Lớp yếu | 73,65% | 75,06% | 75,57% | **76,86%** | **+1,92** | Stage 2 đạt **76,86%** (+3,21 vs `v0`) |
| `building` (2) | Nền lớn | 83,77% | 83,93% | **84,87%** | 84,75% | **+1,10** | Cải thiện thêm |
| `vegetation` (8) | Nền lớn | 85,24% | 85,34% | **86,29%** | 86,11% | **+1,05** | Cải thiện thêm |
| `sky` (10) | Nền lớn | 95,12% | 95,14% | **95,45%** | 94,99% | +0,33 | Ổn định |
| `car` (13) | Nền lớn | 87,36% | **87,43%** | 87,14% | 87,37% | -0,22 | Ổn định |
| `road` (0) | Nền lớn | **93,76%** | 93,59% | 92,82% | 92,05% | -0,94 | Đổi lại biên vật thể nhỏ sắc hơn |
| `fence` (4) | Lớp yếu | **48,67%** | 48,33% | 46,96% | 45,52% | -1,71 | — |
| `truck` (14) | Trung bình | 47,00% | **48,44%** | 44,98% | 45,27% | -2,02 | — |
| `sidewalk` (1) | Trung bình | **61,85%** | 61,73% | 59,77% | 59,04% | -2,08 | — |
| `wall` (3) | Lớp yếu | 36,79% | **37,12%** | 32,77% | 31,78% | -4,02 | — |
| `train` (16) | Cực hiếm | 0,00% | 0,00% | 0,00% | 0,00% | 0,00 | Cần thêm mẫu `train` đúng domain BDD100K |
| **Trung bình (`mIoU`)** | **19 lớp** | **57,34%** | **57,96%** | **59,25%** | **59,25%** | **+1,91** | **Flip TTA: `57,88% → 59,17% → 59,81%` (+1,93)** |

---

## 2026-12-07 — Thiết lập cơ sở nhánh `vanh`

- Nhánh `vanh`, owner `VANH`, model SegFormer-B0 Cityscapes, dữ liệu `data_v0`.
- Dùng 4 danh sách split cố định của nhóm: `train` (6.500), `minival` (500), `test` (1.000) và `vis_ids` (24).
- Bước 6B ghi lịch sử và log từng run trong `progress/vietanh/` ở thư mục artifact. Bước 8 bổ sung kết quả test, pixel mAP theo histogram 1.000 bin, benchmark FP16 batch 1 và điểm flip TTA khi bật. Bước 10 đóng gói báo cáo.
- CE thường và CE crop ưu tiên đèn đạt `49,72%` và `50,16%` mIoU minival trong lần thử 10 epoch trên Kaggle; mốc CE 8.000 bước ban đầu đạt `56,92%` mIoU test so với B0 zero-shot `44,31%`.
