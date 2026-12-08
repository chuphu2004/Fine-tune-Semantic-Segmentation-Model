# Tiến độ Nguyễn Việt Anh

## 2026-12-08

- Chốt phương án mở rộng dữ liệu 2 pha tại [DATA_EXPANSION_PLAN.md](DATA_EXPANSION_PLAN.md):
  - `data_v1`: bổ sung dữ liệu ngoài có sẵn nhãn (`ACDC night/rain`, `NightCity`, `Mapillary Vistas` lọc lớp yếu `train`/`rider`/`motorcycle`/`bicycle`/`traffic light`/`pole`/`wall`/`bus`), chuẩn hóa `1280×720` và `19 trainId`, xuất 2.400 ảnh bổ sung trên Kaggle (`train_v1.txt` = 8.900 ảnh), kết hợp fine-tune 2 giai đoạn để thích nghi domain BDD100K.
  - `data_v2`: Active Learning có người review trên `BDD100K 100K` (lọc ảnh `night`/`dawn/dusk` và `rainy` có box lớp yếu, loại trùng split, query theo uncertainty, pre-label + SAM hỗ trợ rồi sửa tay).
  - Giữ cố định `minival` (500) và `test` (1.000) để đo ablation `data_v0 → data_v1 → data_v2`.
- Hoàn tất chạy `data_v0` 20 epoch trên Kaggle (`train_v0_20e`, Version 3):
  - `minival`: CE crop thường `50,41%`, CE crop ưu tiên đèn `50,68%` (chọn làm pilot).
  - `test` (1.000 ảnh BDD100K): `57,34%` mIoU (`57,88%` với Flip TTA, `73,95%` pixel mAP, `+13,03` điểm % so với B0 zero-shot `44,31%`).
- Hoàn tất chạy `data_v1` 20 epoch + Giai đoạn 2 Domain Adaptation 4 epoch trên Kaggle (`train_v1_20e`, Version 3):
  - Giai đoạn 1 (`data_v1`, 8.900 ảnh): `control` đạt `50,55%` minival; `light_crop` đạt `50,93%` minival (`57,77%` test, `58,91%` TTA, `74,23%` mAP).
  - Giai đoạn 2 (Domain Adaptation 4 epoch trên BDD100K gốc): `control__adapt_e4` đạt **`51,13%` minival**, **`57,96%` test** (`+0,62` điểm % so với `data_v0`), **`59,17%` Flip TTA** (`+1,29` điểm % so với `data_v0`), **`74,63%` pixel mAP**, `+13,64` điểm % so với B0 zero-shot.
  - Benchmark `Tesla T4` FP16 batch 1 (`512×910 → 720×1280`): `20,48 ms` (`48,82 FPS`), `0,40 GB` VRAM.
  - Các lớp yếu tăng mạnh trên `test` so với `data_v0`: `motorcycle` (`46,14% → 50,42%`, `+4,28`), `rider` (`44,84% → 49,12%`, `+4,28`), `bicycle` (`51,77% → 53,68%`, `+1,91`), `truck` (`47,00% → 48,44%`, `+1,44`), `bus` (`73,65% → 75,06%`, `+1,41`), `pole` (`38,78% → 39,49%`, `+0,71`), `wall` (`36,79% → 37,12%`, `+0,33`). Riêng `train` vẫn `0,00%` và `traffic sign` (`43,78% → 41,82%`) cần Pha 2 Active Learning trên `BDD100K 100K`.

## 2026-12-07

- Nhánh `vanh`, owner `VANH`, model SegFormer-B0 Cityscapes, dữ liệu `data_v0`.
- Dùng 4 danh sách split cố định của nhóm: `train` (6.500), `minival` (500), `test` (1.000) và `vis_ids` (24).
- Colab/Kaggle Bước 6B ghi lịch sử và log từng run trong `progress/vietanh/` ở thư mục artifact. Bước 8 bổ sung kết quả test, pixel mAP theo histogram 1.000 bin, benchmark FP16 batch 1 và điểm flip TTA khi bật. Bước 10 đóng gói báo cáo.
- CE thường và CE crop ưu tiên đèn đã đạt `49,72%` và `50,16%` mIoU minival trong lần thử 10 epoch trên Kaggle. Mốc CE 8.000 bước ban đầu đạt `56,92%` mIoU test so với B0 zero-shot `44,31%`. So điểm trên cùng split; cột delta trong báo cáo VANH dùng zero-shot B0.
