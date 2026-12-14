# PROGRESS: domain_adaptation (lô B02–B04 từ dataset ngoài)

## 2026-12-09
- Đã làm (đủ 6 đầu việc):
  1. Tìm nguồn có nhãn segmentation: COCO 2017 panoptic, NightCity, Dark Zurich. Nighttime Driving (ETH) đã chết link. Cityscapes, ACDC, Mapillary, IDD cần đăng ký nên chưa dùng.
  2. Ưu tiên class rider, bicycle, train, motorcycle, traffic light, person, và ảnh đêm: 386/520 ảnh = 74.2% là ảnh đêm.
  3. Ánh xạ nhãn sang 19 class BDD: `label_mapping/` (Cityscapes labelId → trainId; COCO panoptic → BDD kèm luật R1 cho rider).
  4. Chuẩn hóa: crop 16:9 giữ vùng class mục tiêu → resize 1280×720; JPEG q95, mask PNG mode `L` với giá trị 0–18/255.
  5. Tự QC: kiểm máy 520/520 cặp, 0 lỗi; 0 ảnh gần trùng 10 000 ảnh BDD seg; loại 6/526 ảnh; soát bằng mắt, phát hiện và sửa lỗi hệ thống capo của NightCity (SELF-01).
  6. Chuẩn bị cho train và Active Learning: `added_data/B0x/`, `data_manifest.csv`, `al/al_features.csv`, `scripts/export_for_training.py`, `scripts/al_select.py`.
- Kết quả / số liệu: B02 260 ảnh, B03 238, B04 22, tổng **520 ảnh** (yêu cầu ≥ 400). So với BDD, tỉ lệ pixel tăng: rider ×96, motorcycle ×97, bicycle ×103, train ×58, person ×8.6, traffic light ×4.0 (`stats/class_pixel_stats.csv`, `vis/class_pixel_share.png`). Chi tiết: `batches/B02.md`, `B03.md`, `B04.md`, `qc_self/SELF_QC_REPORT.md`.
- Vướng mắc / cần team quyết:
  - License: NightCity và Dark Zurich chỉ cho dùng phi thương mại; Dark Zurich **cấm phân phối lại**, nên chỉ để trên Drive nội bộ. Ảnh COCO có license CC theo từng ảnh; 147/238 ảnh không còn trang Flickr để ghi tên tác giả, nên ghi URL gốc.
  - Vùng invalid của Dark Zurich: giữ nhãn hay để `255`? (B04.md)
  - B03 (COCO) khác miền dashcam. Đề xuất train `+B02+B04` trước, sau đó mới `+B03` (`al/README.md`).
- Lô B01 (copy-paste, 2026-12-07) giữ nguyên. Các lô mới đánh mã tiếp theo là B02–B04 và nằm trong `progress/thu/domain_adaptation/`.
- Dữ liệu: 3 file zip + `SHA256SUMS.txt` trên [Drive M33](https://drive.google.com/drive/folders/1j9E6ts-U6Wfxj6iy1yN2wQbA68aChtdI?usp=sharing).
- Việc tiếp theo: Hương QC; sau khi Release thì chạy `export_for_training.py`. Khi có per-class IoU của run mới thì chạy `al_select.py` để chọn lô B05.
