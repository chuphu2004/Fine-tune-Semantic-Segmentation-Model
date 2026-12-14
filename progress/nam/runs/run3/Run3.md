# Run 3 · SegMAN-S trên QC1211

Bản xuất từ [ô Colab đã chạy](https://colab.research.google.com/drive/1CO0T7u5ZZbYGjW6DfwzI4A8-Um9i3HIP?hl=vi#scrollTo=hKz8FvDFXfbZ). R3 chạy đủ 11.520 bước. Checkpoint được chọn theo mIoU trên 717 ảnh mini-val, đạt 61,4328% ở bước 9.216 (epoch 8). Epoch 10 đạt 61,11%. So với R2 cùng cách đánh giá, R3 tăng 0,6244 điểm phần trăm và cải thiện 14/19 lớp.

500 ảnh BDD100K không có nhãn buổi chỉ tham gia cột chung. Các nhóm sáng, chiều, tối lần lượt có 51, 23 và 143 ảnh. Điểm theo buổi phụ thuộc cả số lượng ảnh và lớp có mặt. Giá trị 0 của lớp hiếm cần được kiểm tra cùng độ phủ nhãn trước khi diễn giải. Không dùng kết quả test của các run cũ trong notebook để báo cáo cho R3.

| IoU (%) | Chung | Sáng | Chiều | Tối | So với R2 (điểm %) |
|---|---:|---:|---:|---:|---:|
| mIoU | 61.43 | 62.96 | 66.23 | 51.72 | +0.62 |
| road | 91.87 | 91.69 | 96.09 | 93.07 | -0.02 |
| sidewalk | 59.16 | 57.31 | 68.29 | 52.53 | +0.53 |
| building | 81.27 | 84.91 | 89.55 | 76.70 | +0.24 |
| wall | 42.73 | 58.59 | 59.00 | 28.66 | -0.73 |
| fence | 50.45 | 56.96 | 64.35 | 20.72 | +0.64 |
| pole | 38.75 | 51.24 | 55.60 | 34.59 | +0.64 |
| traffic light | 32.00 | 60.88 | 70.30 | 24.14 | +0.33 |
| traffic sign | 43.76 | 40.08 | 48.94 | 35.13 | +0.74 |
| vegetation | 81.14 | 87.53 | 89.88 | 71.36 | +0.29 |
| terrain | 43.83 | 65.33 | 55.77 | 32.17 | +0.38 |
| sky | 93.24 | 96.71 | 97.60 | 89.56 | -0.00 |
| person | 59.42 | 62.93 | 69.92 | 36.48 | -0.33 |
| rider | 55.18 | 50.84 | 74.23 | 53.42 | +3.23 |
| car | 84.71 | 87.20 | 64.88 | 79.93 | +0.15 |
| truck | 61.68 | 54.06 | 40.52 | 49.45 | +0.46 |
| bus | 59.41 | 87.29 | 0.00 | 41.75 | -0.79 |
| train | 73.36 | 0.00 | 91.71 | 47.59 | +2.00 |
| motorcycle | 63.68 | 67.73 | 52.00 | 64.79 | +1.42 |
| bicycle | 51.58 | 35.02 | 69.73 | 50.55 | +2.69 |

## Tệp đi kèm

- Run3.ipynb giữ output gốc. Dùng để đối chiếu, không chạy toàn bộ notebook này.
- train.log, epochs.csv, best_minival_by_time.csv, summary.json và plan.json lưu số liệu, cấu hình và mã kiểm tra SHA-256 của notebook.
- Checkpoint được ghi tại MyDrive/M33/checkpoints/segman_s__colab_t4__NAM__qc1211_r3_181820c1de trên Drive của phiên train. Bản ZIP cục bộ không chứa best.pt hoặc last.pt.
