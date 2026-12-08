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
| **6. `v2` Tuned trên `data_v1`** *(đang chạy)* | `data_v1` → `data_v0` | **Đổi loss `0.75 CE + 0.25 Soft Dice`**, `head_lr_mult=4`, `Cosine` LR, `rare_crop` đa lớp hiếm, train `640×640` / eval `720p`, **Stage 2 Adapt 10 epoch** | *Đang đo* | *Đang đo* | *Đang đo* | *Đang đo* | *Đang đo* |

- **Benchmark tốc độ & tài nguyên** (`Tesla T4`, FP16, batch 1, input `512×910 → 720×1280`, `3,72M` params, `best.pt` `14,3 MB`):
  - Suy luận thường: **`20,48 ms`** (`48,82 FPS`), đỉnh VRAM **`0,40 GB`**.
  - Suy luận Flip TTA: **`40,64 ms`** (`24,61 FPS`), đỉnh VRAM **`0,41 GB`**.

### 2. Bảng so sánh IoU 19 lớp trên tập `test` (1.000 ảnh BDD100K)

| Lớp (`trainId`) | Nhóm | `data_v0` (20e `light_crop`) | `data_v1` Stage 1 (20e `light_crop`) | `data_v1` + Stage 2 Adapt (4e) | Δ (`v1` Stage 1 vs `v0`) | Δ (`v1+Adapt` vs `v0`) | Ghi chú cải tiến |
|---|---|---:|---:|---:|---:|---:|---|
| `motorcycle` (17) | Lớp yếu | 46,14% | 49,07% | **50,42%** | +2,93 | **+4,28** | Tăng mạnh nhất nhờ bổ sung +410 ảnh & Stage 2 |
| `rider` (12) | Lớp yếu | 44,84% | 46,95% | **49,12%** | +2,11 | **+4,28** | Tăng vọt nhờ +505 ảnh & thích nghi miền |
| `bicycle` (18) | Lớp yếu | 51,77% | 51,40% | **53,68%** | -0,37 | **+1,91** | Stage 2 kéo vượt hẳn `data_v0` |
| `truck` (14) | Trung bình | 47,00% | 48,04% | **48,44%** | +1,04 | **+1,44** | Cải thiện ổn định ở cả 2 giai đoạn |
| `bus` (15) | Lớp yếu | 73,65% | **75,77%** | 75,06% | **+2,12** | +1,41 | Bổ sung +593 ảnh giúp tăng rõ rệt |
| `pole` (5) | Lớp nhỏ | 38,78% | 39,22% | **39,49%** | +0,44 | **+0,71** | Tăng đều qua từng bước |
| `wall` (3) | Lớp yếu | 36,79% | 36,03% | **37,12%** | -0,76 | **+0,33** | Stage 2 khôi phục & vượt `data_v0` |
| `building` (2) | Nền lớn | 83,77% | **83,94%** | 83,93% | +0,17 | +0,16 | Ổn định |
| `vegetation` (8) | Nền lớn | 85,24% | **85,37%** | 85,34% | +0,13 | +0,10 | Ổn định |
| `car` (13) | Nền lớn | 87,36% | **87,48%** | 87,43% | +0,12 | +0,07 | Ổn định |
| `terrain` (9) | Lớp yếu | 46,72% | **48,33%** | 46,79% | **+1,61** | +0,07 | Tăng mạnh ở Stage 1 |
| `sky` (10) | Nền lớn | 95,12% | 95,06% | **95,14%** | -0,06 | +0,02 | Ổn định |
| `person` (11) | Trung bình | **59,47%** | 59,38% | 59,38% | -0,09 | -0,09 | Không bị suy giảm |
| `sidewalk` (1) | Trung bình | 61,85% | **62,55%** | 61,73% | **+0,70** | -0,12 | Giữ ổn định |
| `road` (0) | Nền lớn | 93,76% | **93,89%** | 93,59% | +0,13 | -0,17 | Giữ ổn định |
| `fence` (4) | Lớp yếu | **48,67%** | 48,06% | 48,33% | -0,61 | -0,34 | Stage 2 kéo hồi một nửa chênh lệch |
| `traffic light` (6) | Lớp nhỏ | 44,80% | **45,86%** | 44,34% | **+1,06** | -0,46 | Bản `light_crop` đạt **45,86%** (+1,06); bản `control` không ưu tiên đèn |
| `traffic sign` (7) | Lớp nhỏ | **43,78%** | 41,18% | 41,82% | -2,60 | -1,96 | Khác biệt kiểu biển báo ngoài vs Mỹ; Stage 2 kéo hồi +0,64 |
| `train` (16) | Cực hiếm | 0,00% | 0,00% | 0,00% | 0,00 | 0,00 | Bị đè âm dưới hàm `CE` + `head_lr_mult=10` → xử lý ở `v2` (`CE+Dice` + `rare_crop`) & `data_v2` |
| **Trung bình (`mIoU`)** | **19 lớp** | **57,34%** | **57,77%** | **57,96%** | **+0,43** | **+0,62** | **Flip TTA: `57,88% → 58,91% → 59,17%` (+1,29)** |

---

## 2026-12-07 — Thiết lập cơ sở nhánh `vanh`

- Nhánh `vanh`, owner `VANH`, model SegFormer-B0 Cityscapes, dữ liệu `data_v0`.
- Dùng 4 danh sách split cố định của nhóm: `train` (6.500), `minival` (500), `test` (1.000) và `vis_ids` (24).
- Bước 6B ghi lịch sử và log từng run trong `progress/vietanh/` ở thư mục artifact. Bước 8 bổ sung kết quả test, pixel mAP theo histogram 1.000 bin, benchmark FP16 batch 1 và điểm flip TTA khi bật. Bước 10 đóng gói báo cáo.
- CE thường và CE crop ưu tiên đèn đạt `49,72%` và `50,16%` mIoU minival trong lần thử 10 epoch trên Kaggle; mốc CE 8.000 bước ban đầu đạt `56,92%` mIoU test so với B0 zero-shot `44,31%`.
