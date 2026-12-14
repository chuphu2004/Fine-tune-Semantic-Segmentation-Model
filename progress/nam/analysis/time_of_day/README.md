# M33 · Phân bố 19 lớp theo thời điểm chụp

Đã đếm trực tiếp trên 8.000 mask trainId BDD100K gồm 7.000 train và 1.000 val. Pilot M33 là 400 ảnh pilot train và 100 ảnh pilot val lấy từ bộ train BDD100K gốc.

## Giờ chụp địa phương

Sáng từ 06:00 đến 11:59, chiều từ 12:00 đến 17:59 và tối/đêm từ 18:00 đến 05:59. Đây là các mốc dùng trong bảng. Giờ được tính bằng thời điểm bắt đầu video cộng 10 giây cho frame, rồi đổi múi giờ theo GPS ở gần thời điểm lấy frame. Ảnh thiếu giờ để riêng.

| Phạm vi | Sáng | Chiều | Tối và đêm | Thiếu giờ | Tổng |
|---|---:|---:|---:|---:|---:|
| Toàn bộ BDD100K có mask | 1.225 | 1.646 | 552 | 4.577 | 8.000 |
| Train BDD100K gốc | 1.225 | 1.646 | 552 | 3.577 | 7.000 |
| Val BDD100K gốc | 0 | 0 | 0 | 1.000 | 1.000 |
| Pilot M33 | 109 | 135 | 40 | 216 | 500 |
| Pilot train | 90 | 103 | 33 | 174 | 400 |
| Pilot val | 19 | 32 | 7 | 42 | 100 |

Có 3.430/8.000 ảnh ghép được với log GPS theo ID, trong đó 3.423 có giờ địa phương hợp lệ. Trong pilot, 284/500 ảnh có giờ hợp lệ.
Ảnh val gốc trong bản segmentation này đều thiếu log khớp ID. Số liệu sáng, chiều và tối chỉ đếm các ảnh xác định được giờ.

![Biểu đồ 19 lớp theo giờ chụp](class_by_capture_time.png)

## Nhãn ánh sáng BDD100K

Nhãn ánh sáng là một trường riêng. `daytime` là ban ngày, `dawn/dusk` gộp bình minh và chạng vạng, còn `night` là ban đêm. Một ảnh chụp sau 18:00 vẫn có thể được gán nhãn ban ngày nếu trời còn sáng.

| Phạm vi | Ban ngày | Bình minh/chạng vạng | Ban đêm | Nhãn không xác định | Thiếu nhãn |
|---|---:|---:|---:|---:|---:|
| Pilot M33 | 244 | 31 | 9 | 0 | 216 |
| Toàn bộ BDD100K có mask | 2.905 | 380 | 137 | 8 | 4.570 |

## File để vẽ tiếp

- `group_totals.csv` có số ảnh theo nhóm giờ hoặc nhóm ánh sáng ở từng split.
- `class_counts.csv` có số ảnh chứa lớp và số pixel từng lớp theo nhóm. Một ảnh có thể chứa nhiều lớp. Tỷ lệ pixel dùng tổng pixel hợp lệ trong nhóm làm mẫu số và bỏ nhãn ignore 255.
- `image_groups.csv` có stem từng ảnh và nhóm tương ứng để lọc ảnh theo phạm vi.

Giờ chụp ghép từ gói Info của BDD100K, nhãn ánh sáng ghép từ metadata Period Classification tại revision `abf54b99c7ca5907be8f61ec9dd34a972b32ca7c`. Tên lớp và count lấy từ mask semantic segmentation của dự án.

[Tài liệu tải dữ liệu BDD100K](https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst) · [Định dạng nhãn BDD100K](https://github.com/bdd100k/bdd100k/blob/master/doc/source/format.rst) · [Metadata Period Classification](https://huggingface.co/datasets/dronefreak/BDD100K-Period-Classification/tree/abf54b99c7ca5907be8f61ec9dd34a972b32ca7c)
