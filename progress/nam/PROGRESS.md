# Tiến độ Lưu Nhật Nam · M33

## 2026-12-06 · Hoàn tất SegMAN-S v1

- Run `segman_s__colab_t4__NAM` hoàn thành 10.500 bước trên Tesla T4 với 6.500 ảnh train `data_v0`. Checkpoint ghi 4 giờ 56 phút 44 giây train, chưa tính thời gian đánh giá và lưu checkpoint.
- Trên 500 ảnh minival, mIoU tăng từ 49,37% (SegMAN-S Cityscapes zero-shot) lên 57,34% ở checkpoint tốt nhất, tăng 7,97 điểm phần trăm. `best.pt` ở bước 8.000. `last.pt` ở bước 10.500 dùng để resume.
- Trên 1.000 ảnh test, mIoU tăng từ 56,15% lên 64,25% (+8,11 điểm phần trăm tính từ số liệu đầy đủ). Pixel mAP tăng từ 71,17% lên 80,06%.
- Độ trễ trung bình trên T4, FP16, batch 1 và không TTA là 84,16 ms/ảnh cho zero-shot và 83,68 ms/ảnh cho v1. Đã xuất 24 ảnh so sánh theo `splits/vis_ids.txt`.
- [Báo cáo run](runs/segman_s__colab_t4__NAM.md), [lịch sử train](train_history.csv), [leaderboard](../../results/leaderboard.csv) và [bản notebook có log đánh giá cuối](archive/segman_s__colab_t4__NAM/segman_s_colab_t4.ipynb). SHA-256 của hai checkpoint nằm trong báo cáo run.

## SegMAN-S trên T4

- Model `segman_s` dùng checkpoint Cityscapes chính thức. File gốc có 19 lớp theo đúng thứ tự train ID của M33 và SHA-256 `967c2e91519c404ff15d5a12b2e53da1a7dc5b0aefd0a083339b441ecaadee4e`.
- Dùng cùng train, minival, test và visualization của `data_v0`. Cấu hình notebook là FP16, crop 512×512, batch 2 × tích lũy 4. Benchmark xuất ms/ảnh riêng cho baseline và pilot ở cùng cấu hình.
- Notebook [`segman_s_colab_t4.ipynb`](../../notebooks/segman_s_colab_t4.ipynb) nhận gói `m33_segman_s_colab_v2.zip` qua Drive hoặc hộp tải lên. Lần đầu tạo môi trường riêng, kiểm tra NATTEN và Oflex, tải checkpoint Cityscapes rồi chạy smoke test. Nếu đã đặt ngân sách giờ, mã train đo 50 bước để ước tính số bước. Có thể đặt `FIXED_STEPS` để thử một run ngắn.
- Kiến trúc lấy từ upstream `33c9c261a26d80853f4e50930877ca2863016ae4`. Giữ tensor của checkpoint và native Selective Scan Oflex. Đổi các bước sắp xếp dãy quét Triton sang phép PyTorch tương đương, thống nhất dtype cho các kernel FP16 và dùng running statistics đã học ở nhánh pooling 1×1 để hỗ trợ batch 1. Việc train và chọn checkpoint dùng pipeline M33.
- Đã nạp đủ 711 tensor với `strict=True` và kiểm tra thứ tự quét cùng gradient trên CPU. Decoder dùng 144 kênh theo tensor checkpoint Cityscapes. Đã biên dịch Oflex trên Tesla T4 sau khi bổ sung các đường dẫn header CUDA. Trên Colab, NATTEN và Oflex chạy forward/backward FP16 thành công và SegMAN-S vượt qua một bước tối ưu với checkpoint Cityscapes.
- File kết quả ghi vào `MyDrive/M33/nam/results/segman_s__colab_t4__NAM/` và checkpoint vào `MyDrive/M33/checkpoints/segman_s__colab_t4__NAM/`. Chỉ bật `RUN_FINAL_EVAL` sau khi đã chốt model.
