# Ánh xạ nhãn nguồn → 19 class BDD100K (train ID, README §2.2)

Mọi pixel không chắc chắn hoặc không thuộc 19 class → `255` (ignore), đúng README §3.1.

## 1. NightCity (B02) — Cityscapes `labelIds` → `trainIds`

NightCity dùng đúng bộ nhãn Cityscapes (34 labelIds). Dùng bảng chính thức `cityscapesScripts/helpers/labels.py` (cài trong `scripts/common.py::CS_LABELID_TO_TRAINID`):

| labelId | Cityscapes | trainId BDD | | labelId | Cityscapes | trainId BDD |
|---|---|---|---|---|---|---|
| 7 | road | 0 | | 23 | sky | 10 |
| 8 | sidewalk | 1 | | 24 | person | 11 |
| 11 | building | 2 | | 25 | rider | 12 |
| 12 | wall | 3 | | 26 | car | 13 |
| 13 | fence | 4 | | 27 | truck | 14 |
| 17 | pole | 5 | | 28 | bus | 15 |
| 19 | traffic light | 6 | | 31 | train | 16 |
| 20 | traffic sign | 7 | | 32 | motorcycle | 17 |
| 21 | vegetation | 8 | | 33 | bicycle | 18 |
| 22 | terrain | 9 | | còn lại (0–6, 9, 10, 14–16, 18, 29, 30, -1) | unlabeled, ego vehicle, rectification border, out of roi, static, dynamic, ground, parking, rail track, guard rail, bridge, tunnel, polegroup, caravan, trailer, license plate | 255 |

Đây là đúng định nghĩa đã sinh ra mask BDD100K (BDD100K seg dùng train ID Cityscapes), nên không mất nghĩa class.

## 2. Dark Zurich val (B04)

Dataset cung cấp sẵn `*_gt_labelTrainIds.png` theo đúng 19 class Cityscapes → **không cần ánh xạ**, chỉ resize. Vùng "invalid" (quá tối, nhãn được gán nhờ ảnh ban ngày cùng vị trí) **giữ nhãn**: tác giả dataset khẳng định nhãn này tin cậy; tỉ lệ invalid ghi vào manifest (`notes`), ảnh có > 20% invalid được gắn `can_review`.

## 3. COCO 2017 panoptic (B03)

Bảng đầy đủ: [`coco_panoptic_to_bdd19.csv`](coco_panoptic_to_bdd19.csv) (cột `rationale` giải thích từng dòng). Tóm tắt:

| BDD | Nguồn COCO |
|---|---|
| road | road |
| sidewalk | pavement-merged |
| building | building-other-merged, house, roof |
| wall | wall-brick/stone/tile/wood, wall-other-merged |
| fence | fence-merged |
| traffic light | traffic light |
| traffic sign | stop sign |
| vegetation | tree-merged, flower |
| terrain | grass-merged, dirt-merged, gravel, sand |
| sky | sky-other-merged |
| person / rider | person (rider theo luật R1) |
| car, truck, bus, train, motorcycle, bicycle | cùng tên |
| **255** | VOID, railroad, bridge, platform, snow, mountain, rock, window, door, light, banner, động vật, đồ vật… |

**Luật R1 (person → rider).** COCO không có class rider. Một `person` (không phải crowd) được đổi thành `rider` khi tồn tại một `bicycle`/`motorcycle` sao cho, trên bbox: (a) giao bbox ≥ 20% diện tích bbox người; (b) tâm ngang của người nằm trong bề ngang xe; (c) đỉnh đầu người cao hơn đỉnh xe; (d) chân người cao hơn đáy xe ít nhất 5% chiều cao xe (người đứng dắt xe có chân chạm đất ngang bánh xe → vẫn là `person`, đúng quy tắc CAL-01 trong README §0.5). Xe giữ nguyên class bicycle/motorcycle như Cityscapes. Ảnh có rider từ R1 được gắn `can_review`.

**Hạn chế đã biết (ghi để Hương QC):**
- COCO không có class `pole`; cột đèn, cột điện nằm trong segment xung quanh hoặc VOID → `pole` gần như vắng trong B03 (xem `stats/class_pixel_stats.csv`). Không gây nhãn sai cho class mục tiêu.
- `traffic sign` chỉ có stop sign; biển báo khác bị gộp vào nền/VOID → có thể là `bo_sot` ở class không phải mục tiêu (mức `chinh`), đã chấp nhận vì không ảnh hưởng class mục tiêu.
- Biên mask COCO là polygon thô hơn BDD → lỗi `sai_mask` nhỏ ở biên là dự kiến.
