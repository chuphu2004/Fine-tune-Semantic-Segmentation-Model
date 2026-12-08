# Tiến độ Nguyễn Việt Anh

## 2026-12-08

- Chốt phương án mở rộng dữ liệu 2 pha tại [DATA_EXPANSION_PLAN.md](DATA_EXPANSION_PLAN.md):
  - `data_v1`: bổ sung dữ liệu ngoài có sẵn nhãn (`ACDC night/rain`, `NightCity`, `Mapillary Vistas` lọc lớp yếu `train`/`rider`/`motorcycle`/`bicycle`/`traffic light`/`pole`/`wall`/`bus`), chuẩn hóa `1280×720` và `19 trainId`, xuất 2.400 ảnh bổ sung trên Kaggle (`train_v1.txt` = 8.900 ảnh), kết hợp fine-tune 2 giai đoạn để thích nghi domain BDD100K.
  - `data_v2`: Active Learning có người review trên `BDD100K 100K` (lọc ảnh `night`/`dawn/dusk` và `rainy` có box lớp yếu, loại trùng split, query theo uncertainty, pre-label + SAM hỗ trợ rồi sửa tay).
  - Giữ cố định `minival` (500) và `test` (1.000) để đo ablation `data_v0 → data_v1 → data_v2`.
- Hoàn tất chạy `data_v0` 20 epoch trên Kaggle (`train_v0_20e`, Version 3):
  - `minival`: CE crop thường `50,41%`, CE crop ưu tiên đèn `50,68%` (chọn làm pilot).
  - `test` (1.000 ảnh BDD100K): `57,34%` mIoU (`57,88%` với Flip TTA, `73,95%` pixel mAP, `+13,03` điểm % so với B0 zero-shot `44,31%`).

## 2026-12-07

- Nhánh `vanh`, owner `VANH`, model SegFormer-B0 Cityscapes, dữ liệu `data_v0`.
- Dùng 4 danh sách split cố định của nhóm: `train` (6.500), `minival` (500), `test` (1.000) và `vis_ids` (24).
- Colab/Kaggle Bước 6B ghi lịch sử và log từng run trong `progress/vietanh/` ở thư mục artifact. Bước 8 bổ sung kết quả test, pixel mAP theo histogram 1.000 bin, benchmark FP16 batch 1 và điểm flip TTA khi bật. Bước 10 đóng gói báo cáo.
- CE thường và CE crop ưu tiên đèn đã đạt `49,72%` và `50,16%` mIoU minival trong lần thử 10 epoch trên Kaggle. Mốc CE 8.000 bước ban đầu đạt `56,92%` mIoU test so với B0 zero-shot `44,31%`. So điểm trên cùng split; cột delta trong báo cáo VANH dùng zero-shot B0.
