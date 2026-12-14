# Phân tích dữ liệu M33

| Câu hỏi | Tài liệu |
|---|---|
| Lớp nào có IoU thấp trước fine-tune? | [Baseline B1 trên 500 ảnh mini-val](baseline/README.md) · [IoU từng lớp](baseline/per_class_minival.csv) |
| Mẫu pilot phân bố ra sao? | [Biểu đồ](baseline/pilot_distribution.png) · [Số liệu](baseline/pilot_distribution.csv) |
| Lớp nào được bổ sung? | [Phân bố lớp](bonus/data_bonus_class_distribution.png) · [Ví dụ mask](bonus/data_bonus_mask_examples.jpg) |
| Dữ liệu thay đổi thế nào theo buổi? | [Cách phân nhóm](time_of_day/README.md) · [Biểu đồ](time_of_day/class_by_capture_time.png) · [Số liệu](time_of_day/class_counts.csv) |

[Báo cáo dữ liệu](../data_report.html) tổng hợp bộ QC1211. [Đối chiếu mask cũ](bonus/test_qc_phu_mask_comparison.csv) lưu kết quả tại thời điểm so sánh các nhãn trước khi đồng bộ. Dùng [manifest QC1211](../../../splits/qc1211/README.md) để xác định dữ liệu của Run 5.
