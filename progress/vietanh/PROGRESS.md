# Tiến độ Nguyễn Việt Anh

## 2026-12-08

- Chốt phương án mở rộng dữ liệu 2 pha tại [DATA_EXPANSION_PLAN.md](DATA_EXPANSION_PLAN.md):
  - `data_v1`: bổ sung dữ liệu ngoài có sẵn nhãn (ACDC Night, NightCity/NightCity+, Mapillary Vistas lọc lớp hiếm `train`/`rider`/`motorcycle`/`bicycle`/`wall`/`bus`), chuẩn hóa `1280×720` và `19 trainId`, đóng gói riêng thành `m33_external_v1.zip` lưu trên Google Drive / Kaggle Private Dataset (không commit ảnh lên Git), kết hợp fine-tune 2 giai đoạn để thích nghi domain BDD100K.
  - `data_v2`: Active Learning có người review trên `BDD100K 100K` (lọc ảnh `night`/`dawn/dusk` có box lớp yếu, loại trùng split, query theo uncertainty, pre-label + SAM hỗ trợ rồi sửa tay).
  - Giữ cố định `minival` (500) và `test` (1.000) để đo ablation `data_v0 → data_v1 → data_v2`.

## 2026-12-07

- Nhánh `vanh`, owner `VANH`, model SegFormer-B0 Cityscapes, dữ liệu `data_v0`. Phú thử B1/B2 trên nhánh `phu` (21a19fc6). Nam chạy SegMAN-S trên nhánh `LuuNam` (c02be4bf).
- Bốn danh sách train, minival, test và vis_ids trùng Git blob với cả hai nhánh. Dùng 6.500/500/1.000 ảnh và 24 ID visualization.
- Colab Bước 6B ghi lịch sử và log từng run trong `progress/vietanh/` ở thư mục artifact. Bước 8 bổ sung kết quả test, pixel mAP theo histogram 1.000 bin, benchmark FP16 batch 1 và điểm flip TTA khi bật. Bước 10 đóng gói báo cáo. Giữ tên run cũ để Colab tiếp tục nhận đúng checkpoint.
- CE thường và CE crop ưu tiên đèn đã đạt 49,72% và 50,16% mIoU minival trong lần thử 10 epoch trên Kaggle. Mốc CE 8.000 bước ban đầu đạt 56,92% mIoU test so với B0 zero-shot 44,31%. Các lần chạy lịch 20 epoch cần đọc artifact thực tế trước khi kết luận.
- Phú báo B2 đạt 63,27% mIoU test và Nam báo SegMAN-S đạt 64,25%. So điểm tuyệt đối trên cùng split; cột delta trong báo cáo VANH dùng zero-shot B0. Latency cần đi kèm GPU, precision và kích thước ảnh.
