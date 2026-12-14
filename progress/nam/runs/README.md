# SegMAN-S · Lưu Nhật Nam

[Báo cáo tổng hợp](../model_report_nam.md) · [Bảng kết quả](history_from_report.csv) · [Báo cáo HTML](../model_report_nam.html)

| Lượt | Tài liệu và kết quả |
| --- | --- |
| BDD100K v1 | [Báo cáo gốc](segman_s__colab_t4__NAM.md) |
| Trước QC | [Zero-shot](pre_qc_zero_shot/) và [CE](pre_qc_ce/) |
| [Run 1](run1/) | CE có trọng số. Các file metrics là kết quả gốc. Cấu hình suy luận đã chọn nằm trong inference.json. |
| [Run 2](run2/) | Cấu hình và kết quả theo epoch. Ô R2 nằm trong [notebook Run 3](run3/Run3.ipynb). |
| [Run 3](run3/Run3.md) | Tiếp tục từ Run 2. Notebook lưu cả đầu ra cũ, chỉ chạy từng ô cần thiết. |
| [Run 4](run4/) | Khởi tạo từ Run 3, ưu tiên crop lớp khó. Kết quả test dùng multi + detail. |
| [Run 5](run5/) | Khởi tạo từ Run 3, dùng CE và Dice. Chọn epoch 9 trên mini-val, suy luận multi + plain. |

Các CSV có hậu tố `_from_report.csv` được trích từ bảng trong báo cáo tổng hợp, tính theo phần trăm và giữ độ chính xác hiển thị. Ô trống là số đo chưa có. Run 5 có [kết quả mini-val](run5/selected_minival_by_time.json), [kết quả test](run5/metrics_test.json), [IoU theo buổi](run5/test_by_time.csv) và [cấu hình suy luận](run5/inference.json) xuất từ Colab. Các tệp gốc lưu mIoU dưới dạng tỷ lệ từ 0 đến 1. Các cột theo buổi chỉ tính phần dữ liệu bổ sung có thông tin buổi. Dữ liệu và checkpoint được lưu riêng.
