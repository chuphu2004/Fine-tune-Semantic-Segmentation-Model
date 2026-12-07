# Tiến độ Nguyễn Việt Anh

## 2026-12-07

- Nhánh `vanh`, owner `VANH`, model SegFormer-B0 Cityscapes, dữ liệu `data_v0`. Phú thử B1/B2 trên nhánh `phu` (21a19fc6). Nam chạy SegMAN-S trên nhánh `LuuNam` (c02be4bf).
- Bốn danh sách train, minival, test và vis_ids trùng Git blob với cả hai nhánh. Dùng 6.500/500/1.000 ảnh và 24 ID visualization.
- Colab Bước 6B ghi lịch sử và log từng run trong `progress/vietanh/` ở thư mục artifact. Bước 8 bổ sung kết quả test, pixel mAP theo histogram 1.000 bin, benchmark FP16 batch 1 và điểm flip TTA khi bật. Bước 10 đóng gói báo cáo. Giữ tên run cũ để Colab tiếp tục nhận đúng checkpoint.
- CE thường và CE crop ưu tiên đèn đã đạt 49,72% và 50,16% mIoU minival trong lần thử 10 epoch trên Kaggle. Mốc CE 8.000 bước ban đầu đạt 56,92% mIoU test so với B0 zero-shot 44,31%. Các lần chạy lịch 20 epoch cần đọc artifact thực tế trước khi kết luận.
- Phú báo B2 đạt 63,27% mIoU test và Nam báo SegMAN-S đạt 64,25%. So điểm tuyệt đối trên cùng split; cột delta trong báo cáo VANH dùng zero-shot B0. Latency cần đi kèm GPU, precision và kích thước ảnh.
