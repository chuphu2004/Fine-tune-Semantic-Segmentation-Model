# M33 · Baseline SegFormer-B1 cho team Data

Baseline đạt **mIoU 40,99%** trên 500 ảnh minival BDD100K, đánh giá ở 1280×720 với 19 lớp. Model là SegFormer-B1 Cityscapes zero-shot, chạy một lượt dự đoán mỗi ảnh và bỏ qua pixel có nhãn 255. Pixel accuracy đạt **85,20%**, mAcc **53,12%** và pixel mAP **53,60%**.

Kết quả inference lấy từ run đã lưu của nhóm `segformer_b1__zeroshot`. Điểm được tính lại từ confusion matrix và AP histogram. Danh sách ID của các split khớp với gói pilot đầu vào, và tổng pixel ground truth của từng lớp trên minival khớp với thống kê trong ZIP.

## Lớp ưu tiên

Sampler lấy ngưỡng IoU dưới mIoU. Có 13/19 lớp đạt điều kiện. Đây là 7 lớp có IoU thấp nhất.

| Lớp | IoU minival | Ảnh có lớp trong minival | Ảnh có lớp trong pilot train mới |
|---|---:|---:|---:|
| train | 0,12% | 2/500 | 39/400 |
| traffic light | 17,63% | 222/500 | 217/400 |
| wall | 19,13% | 79/500 | 85/400 |
| bus | 19,69% | 64/500 | 90/400 |
| rider | 23,96% | 26/500 | 86/400 |
| pole | 25,39% | 476/500 | 390/400 |
| traffic sign | 25,49% | 366/500 | 318/400 |

Lớp `train` chỉ xuất hiện trong 2/500 ảnh minival, nên điểm riêng của lớp này rất nhạy với từng ảnh.

## Pilot 400 train và 100 val

Pilot chạy sampler từ ZIP với baseline JSON và seed 42 cho train, 43 cho val. Trước khi loại những lớp đã hết ảnh, sampler phân đều 20% xác suất cho 19 lớp và phân 80% còn lại cho các lớp yếu theo trọng số `1 − IoU`. Ngưỡng hiện diện là một pixel. Một ảnh có thể được tính trong nhiều hàng.

| Lớp | Ngẫu nhiên cùng pool | Pilot gốc trong ZIP | Pilot theo IoU |
|---|---:|---:|---:|
| train | 4/400 | 24/400 | 39/400 |
| traffic light | 194/400 | 222/400 | 217/400 |
| wall | 58/400 | 70/400 | 85/400 |
| bus | 58/400 | 85/400 | 90/400 |
| rider | 20/400 | 67/400 | 86/400 |
| pole | 378/400 | 377/400 | 390/400 |
| traffic sign | 297/400 | 312/400 | 318/400 |

Đã kiểm tra 500 ảnh RGB đọc được, mask dùng đúng trainId, mỗi danh sách có đủ 19 lớp, không lặp ID và không giao với test. Đợt lấy mẫu dùng 6.497/6.500 ảnh train và 499/500 ảnh minival có đủ cặp ảnh và mask trên máy. Bốn ID vắng mặt được ghi trong `verification.json`. Điểm baseline vẫn là kết quả trên đủ 500 ảnh minival theo split của nhóm.

`pilot_train.txt` và `pilot_val.txt` chứa stem của ảnh trong thư mục train gốc của BDD100K. Dùng pilot train để rà ảnh và mask tham chiếu khi bổ sung dữ liệu cho lớp ưu tiên. Dùng pilot val để soi mẫu. Đo thay đổi so với baseline trên minival đầy đủ và dùng test chung cho báo cáo cuối.

## File bàn giao

- `per_class_minival.csv` có đủ 19 lớp, IoU dạng 0–1, thứ hạng, số ảnh và số pixel ground truth.
- `metrics_minival.json` tương thích với tham số `--baseline-iou` của sampler trong gói đầu vào.
- `pilot_distribution.csv` và `sampling_meta.json` có thống kê lấy mẫu và tham số đã dùng. `pilot_distribution.png` trình bày phân bố lớp.
- `baseline_minival.png` hiển thị IoU của từng lớp và đường ngưỡng mIoU.
- `verification.json`, `config.yaml` và hai file NumPy lưu thông tin để đối chiếu kết quả.
