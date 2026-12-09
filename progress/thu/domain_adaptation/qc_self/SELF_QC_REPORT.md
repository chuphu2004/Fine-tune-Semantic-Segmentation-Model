# Báo cáo tự QC trước khi giao Hương — B02, B03, B04 (2026-12-09)

Đây là phần tự kiểm của người nộp, **không thay** QC 5 bước của Hương (README §0.5). Mục đích là để lô vào QC không còn lỗi bước 1 (lỗi máy, mức `nang`) và mọi điểm nghi ngờ đã được đánh dấu `can_review`.

## 1. Dữ liệu và phiên bản

| Lô | Nguồn | Số ảnh nộp | Ảnh đêm | Loại khi tự QC | Thư mục |
|---|---|---|---|---|---|
| B02 | NightCity | 260 | 260/260 = 100% | 0/260 | `added_data/B02/` |
| B03 | COCO 2017 panoptic | 238 | 104/238 = 43.7% | 2/240 = 0.8% | `added_data/B03/` |
| B04 | Dark Zurich val | 22 | 22/22 = 100% | 4/26 = 15.4% | `added_data/B04/` |
| **Tổng** | | **520** | **386/520 = 74.2%** | 6/526 = 1.1% | |

Manifest: `progress/thu/domain_adaptation/data_manifest.csv` (520 dòng, đủ 22 cột bắt buộc ở README §0.4, thêm `mask_file` và `mask_sha256`). Script: `progress/thu/domain_adaptation/scripts/`.

## 2. Kiểm bằng máy (README §0.5 bước 1), toàn bộ 520 ảnh

`scripts/verify_final.py` → `qc_self/final_verification.txt`: **520 cặp, 0 lỗi**. Các điểm đã kiểm:

- Đủ cặp ảnh–mask; tên `add_<lô>_<nnnn>.jpg` / `add_<lô>_<nnnn>_train_id.png`.
- Ảnh RGB 1280×720; mask 1280×720, mode `L`, giá trị chỉ trong 0–18 và 255.
- `sha256` của ảnh **và** mask khớp manifest; không có ảnh trùng sha256; mọi cột bắt buộc đã điền (ảnh dataset ghi `N/A` cho các cột gen).
- **Rò rỉ dữ liệu đánh giá.** So pHash và dHash 64-bit với **toàn bộ 10 000 ảnh BDD seg** (train 7000, val 1000, test 2000). Đây là tập bao `seg/val`, `minival` và `test` (`qc_self/bdd_seg_phash.csv`). Một ảnh bị coi là gần trùng khi cả hai khoảng Hamming ≤ 10: **0 ảnh**. Các cặp gần nhất (pHash 8–10) đã được mở xem bằng mắt: là cảnh khác nhau (cảnh đêm tối có hash giống nhau một cách ngẫu nhiên). Ảnh lấy từ NightCity, COCO và Dark Zurich, không có ảnh nào từ BDD.
- Trùng giữa các lô (pHash ≤ 6): 0.

## 3. Kiểm chất lượng ảnh và nhãn (`scripts/qc_check.py`, `qc_self/<lô>/qc_auto.csv`)

| Luật | Ngưỡng | Lý do |
|---|---|---|
| Không quá tối | độ sáng TB ≥ 8 và phân vị 95 ≥ 40 | ảnh đen kịt không có tín hiệu |
| Không grayscale | lệch kênh màu TB ≥ 4 | BDD là ảnh màu |
| Không mờ | phương sai Laplacian ≥ 15 | |
| Tỉ lệ `255` | ≤ 40% | BDD khoảng 17.6% |
| Class mục tiêu | ≥ 1 class mục tiêu ≥ 300 px sau resize | mục đích của lô |
| Ngữ cảnh | ≥ 3 class trong ảnh | loại ảnh không phải cảnh đường |
| Hình học | trọng tâm sky cao hơn trọng tâm road | bắt mask lệch hoặc lật |
| Phóng ảnh | ≤ 2.25 lần | tránh ảnh quá vỡ |
| Cảnh báo (không loại) | class mục tiêu chiếm > 30% bề ngang dải 5% đáy ảnh | ego-vehicle bị gán nhãn hoặc cận cảnh → `can_review` |

Ảnh bị loại: `qc_self/<lô>/rejected.csv`. B03 loại 1 ảnh `ignore > 40%` và 1 ảnh quá tối; B04 loại 4 ảnh có class mục tiêu < 300 px.

## 4. Tự soát bằng mắt và các quyết định (calibration)

| Mã | Lô | Vấn đề | Quyết định |
|---|---|---|---|
| SELF-01 | B02 | Nắp capo bị gán `road` ở 21/25 frame NYC/Dubai đã soát, có frame gán `person`/`rider` (BDD để `255`) | Lỗi hệ thống của nhãn NightCity. Với camera NYC/Dubai chỉ giữ frame có ≥ 50% đáy ảnh là `255`; bỏ 181 frame và chọn lại lô. Thêm cảnh báo dải đáy ảnh vào `qc_check.py` |
| SELF-02 | B03 | COCO không có class rider | Dùng luật R1 (`label_mapping/README.md` §3). Soát 24 ảnh ngẫu nhiên: 3/24 có instance sai hoặc sót → đánh dấu cả 114 ảnh R1 là `can_review` |
| SELF-03 | B03 | Thiếu `pole`, `traffic sign` (chỉ có stop sign) | Chấp nhận vì không phải class mục tiêu; ghi rõ trong B03.md |
| SELF-04 | B04 | Vùng invalid (quá tối) vẫn có nhãn | Giữ nhãn theo tác giả dataset; 21/22 ảnh gắn `can_review`. Cần team chốt (xem B04.md) |
| SELF-05 | B03 | License NoDerivs | Loại toàn bộ (crop/resize là phái sinh) |

Ảnh minh họa đã soát: `vis/B02_samples.jpg`, `vis/B03_samples.jpg`, `vis/B04_samples.jpg` (24 ảnh ngẫu nhiên mỗi lô, seed 0).

## 5. Đề xuất cho QC của Hương

- Cả B02 (260) và B03 (238) đều > 100 ảnh, nên theo README duyệt mọi ảnh `can_review` cộng mẫu ngẫu nhiên ≥ 10%. B04 (22 ảnh): duyệt toàn bộ.
- Ưu tiên đo đồng thuận class **rider** ở B03 (luật R1) và **person/rider** ở B02.
- Giới hạn của phần tự soát: chỉ xem 24 ảnh mỗi lô cộng các ca nghi ngờ. Với 0 lỗi trên 24 ảnh, tỉ lệ lỗi thật vẫn có thể tới khoảng 3/24 = 12.5% (độ tin cậy 95%).
