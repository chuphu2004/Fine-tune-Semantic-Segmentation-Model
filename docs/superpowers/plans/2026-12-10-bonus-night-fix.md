# Sửa mask bộ data_bonus phần tối theo review của người dùng + cập nhật CVAT

Người dùng đã duyệt project CVAT 15 `bonus_toi_qc` (http://localhost:8080/projects/15) và yêu cầu:

- Job 198, 199: nhiều mask cách nhau xa, để lộ khe ignore ở giữa → vá khe.
- Job 199: quầng đèn chói (vàng–xanh lục) bị gán vegetation → sửa.
- Job 200, 201: ảnh có tàu, đường ray bị gán road → đường ray thành ignore (no label).
- Job 201: `nightcity_HK_0482.jpg` mang nhãn của một ảnh khác hẳn → rà ca tương tự, loại khỏi task gốc, gom vào 1 task riêng để
  người dùng xem.

Controller đã điều tra và chốt thuật toán + ngưỡng (bằng mắt trên ảnh thật). Hai task dưới đây độc lập (khác file, khác thư mục).

## Global Constraints

- Data gốc (chỉ đọc, không sửa/xóa): `F:\AI20k\work\data_bonus_20261210\data_bonus\toi\images\<stem>.jpg`,
  `...\toi\label\<stem>_train_id.png`. 3452 ảnh.
- Thư mục QC `F:\AI20k\work\data_bonus_20261210\toi_qc\` (gọi là `<qc>`) đã có:
  - `qc_verdict.csv` (header `image,source,verdict,reasons,miou,pacc,gray,ignore`, UTF-8 có thể có BOM → đọc `utf-8-sig`).
  - `b2_pred\<stem>.png`: argmax SegFormer-B2, trainId, PNG mode L, uint8, (720, 1280), giá trị 0..18. Đủ 3452 ảnh.
  - `sam3_rail\<stem>.npz` (326 ảnh có tàu, nguồn không phải dataset thật): `labels` (str), `scores` (float32),
    `masks` = `np.packbits(bool (N, 720, 1280), axis=-1)` → giải: `np.unpackbits(z["masks"], axis=-1)[..., :1280].astype(bool)`.
- Mask hợp lệ: PNG mode `L`, uint8, (720, 1280), giá trị ⊂ {0..18, 255}. trainId: 0 road, 1 sidewalk, 2 building, 3 wall,
  4 fence, 5 pole, 6 traffic light, 7 traffic sign, 8 vegetation, 9 terrain, 10 sky, 11 person, 12 rider, 13 car, 14 truck,
  15 bus, 16 train, 17 motorcycle, 18 bicycle; 255 ignore.
- Nguồn (`source`) = cột `source` trong `qc_verdict.csv`: `phu_night`, `phu_dark`, `m33_pNN`, `add_B02/B03/B04`,
  `acdc_night`, `nightcity`, `enrich_iddaw`, `enrich_nightcity`. "Dataset thật" (nhãn người gán, theo chuẩn Cityscapes):
  `acdc_night`, `nightcity`, `enrich_iddaw`, `enrich_nightcity`.
- Python: `F:\AI20k\venv-yolo\Scripts\python.exe` (numpy, opencv 5.1 `cv2`, PIL, torch+CUDA). KHÔNG có scipy. Không cài package.
- CVAT local `http://localhost:8080`, tài khoản trong `bdd_seg_cvat.py` (không ghi vào repo). Helper `F:\AI20k\tools\cvat_label\bdd_seg_cvat.py`
  (`S`, `BASE`, `ok`, `wait`, `decode`, `CLASSES`, `H`, `W`, `PENDING`, `import_task`, `verify`, `voc_zip`) và
  `F:\AI20k\tools\cvat_label\cvat_qc_import.py` (project 15 được tạo bằng file này). Không sửa `bdd_seg_cvat.py`.
  Không đụng project id 1–13. Không sửa project 15 khi test; test trên project tạm rồi xóa đúng project tạm đó.
- Không commit git. Không sửa file khác ngoài phạm vi task.

## Task 3: `scripts/fix_bonus_night.py` — sửa mask tự động

File mới trong repo, kiểu `scripts/qc_bonus_night.py` (docstring đầu file có lệnh chạy, argparse). Một lệnh:

`python scripts/fix_bonus_night.py [--base DIR] [--data DIR] [--qc DIR] [--out DIR]`

- `--data` mặc định thư mục `toi` ở trên; `--qc` mặc định `<qc>`; `--base` mặc định `<qc>\cvat_current` (mask hiện tại trong
  CVAT, có cả phần người dùng đã sửa tay; tên file `<stem>_train_id.png`); `--out` mặc định `<qc>\fixed`.
- Bỏ qua ảnh có `verdict == reject` trong `qc_verdict.csv` (người dùng đã duyệt xong task reject).
- Mỗi ảnh: `m` = mask base, `p` = `b2_pred`, `g` = ảnh xám (`cv2.cvtColor(..., COLOR_BGR2GRAY)`, full res). Áp 3 luật theo thứ tự,
  mỗi luật trên kết quả của luật trước:

R1 `rail` — chỉ khi có `sam3_rail\<stem>.npz` và nguồn không phải dataset thật:
  `rail` = OR các mask có `score >= 0.3`; nếu `rail.sum() < 5000` bỏ qua; `rail` = closing (`cv2.MORPH_CLOSE`, ellipse 25×25);
  pixel `rail & m ∈ {0, 1, 9}` → 255. (Ray/đá ballast gán road/sidewalk/terrain thành ignore; không đụng train, car, pole…)

R2 `glare` — chỉ nguồn `add_B\d+`:
  `G0 = (m == 8) & (g >= 60) & (p != 8)`; `G = G0 | ((m == 8) & (p != 8) & dilate(G0, ellipse 15×15))`;
  pixel trong `G` → `p` nếu `p ∈ {0, 1, 2, 3, 4, 5, 9, 10}`, ngược lại → 255.

R3 `gap` — chỉ nguồn `acdc_night` và `add_B\d+`:
  - `ign = m == 255`; `thick` = opening (`cv2.MORPH_OPEN`, ellipse (2r+1)×(2r+1), r = 30) của `ign`.
  - Thành phần liên thông (8-connected) của `thick` có diện tích < 15000 px VÀ không chạm hàng cuối ảnh (`top + height < 720`)
    cũng được vá. Vùng vá `thin = ign & (~thick | small_components)`.
  - Không vá pixel đã thành 255 do R1/R2 (giữ ignore đó).
  - Lớp vá: với mỗi class `k` có trong `m` (trừ 255), `d_k = cv2.distanceTransform((m != k).astype(uint8), DIST_L2, 5)`;
    `near = argmin_k d_k`, `dmin = min_k d_k`. Nếu `d_{p}(pixel) <= dmin + 8` thì lấy `p`, ngược lại lấy `near`.
  - Pixel sáng (`g >= 60`) mà lớp vá = 8 (vegetation) → giữ 255 (không tạo lại lỗi glare).
- Ảnh có thay đổi → ghi `<out>\label\<stem>_train_id.png` (đúng định dạng mask, assert trước khi ghi). Ảnh không đổi → không ghi.
- `<out>\fix_log.csv` (UTF-8, mọi ảnh đã xét, kể cả không đổi): `image,source,rail_px,glare_px,gap_px,ignore_before,ignore_after`
  (`ignore_*` 4 chữ số thập phân). In bảng tổng: theo nguồn × luật, số ảnh bị đổi và tổng px.
- Hàm thuần (nhận numpy, trả numpy) cho từng luật để test được không cần file: `fix_rail(m, rail)`, `fix_glare(m, p, g)`,
  `fill_gaps(m, p, g, keep)`; tham số ngưỡng là hằng số đầu file.

### Kiểm tra

- `tests/test_fix_bonus.py` theo kiểu `tests/test_qc_bonus.py` (hàm `test_*`, chạy `python tests/test_fix_bonus.py`), mask giả nhỏ
  hoặc 720×1280:
  - gap: khe ignore rộng 10 px giữa class 2 và 10 bị vá hết; khối ignore 200×300 chạm đáy ảnh giữ nguyên; khối ignore 60×60 ở
    giữa ảnh (cô lập) bị vá; pixel nằm trong `keep` không bị vá; pixel sáng mà lớp vá là 8 giữ 255.
  - glare: vegetation sáng với B2 = 10 → 10; vegetation sáng với B2 = 8 giữ 8; B2 = 13 → 255.
  - rail: rail có lỗ nhỏ (sọc) sau closing phủ kín; road trong rail → 255, car (13) trong rail giữ nguyên; rail < 5000 px không đổi.
- Chạy thật với `--base` = thư mục label gốc (`...\toi\label`) và `--out <qc>\fixed_dryrun` (base CVAT chưa có lúc dev). Báo
  thời gian chạy và bảng tổng. Không ghi vào `<qc>\fixed`.

## Task 4: `F:\AI20k\tools\cvat_label\cvat_qc_update.py` — dump / push / isolate trên CVAT

Script mới (không phải git repo). Import `bdd_seg_cvat as c` và tái dùng `cvat_qc_import` khi hợp lý (được phép tách hàm trong
`cvat_qc_import.py` ra cho dùng chung, miễn hành vi `python cvat_qc_import.py ...` không đổi). Ba sub-command:

### `dump <project_id> <out_dir>`

- Mọi task của project (bỏ task tên còn đuôi `c.PENDING`), mọi job: dựng lại mask từng frame từ shapes: bắt đầu bằng 255, vẽ
  shape theo thứ tự `(z_order, id)` tăng dần, shape sau đè shape trước; label → trainId theo tên trong `c.CLASSES`; shape không
  phải `mask` → lỗi rõ ràng. Ghi `<out_dir>\<stem>_train_id.png` cho mọi frame.
- `<out_dir>\tags.csv`: `image,task_id,job_id,frame,tags` — `tags` = các tag của frame nối `;`, mỗi tag `label` hoặc
  `label:reason` nếu có attribute text.
- In số frame, số ảnh khác mask gốc nếu truyền thêm `--orig <labels_dir>` (để thấy frame người dùng đã sửa).

### `push <project_id> <fixed_label_dir> <fix_log.csv> <backup_dir>`

- Mỗi `<stem>_train_id.png` trong `fixed_label_dir`: tìm (task, job, frame) theo tên ảnh trong project (tên frame = `<stem>.jpg`).
- Mỗi job bị đụng: GET `/api/jobs/{id}/annotations`, lưu nguyên JSON vào `<backup_dir>\job_<id>.json` (trước mọi thay đổi; không
  ghi đè backup đã có). Bỏ shapes của các frame bị sửa, thêm shapes mới: mỗi class có trong mask một shape `type: "mask"`,
  `points` = RLE ngược của `c.decode` (bbox `[left, top, right, bottom]` của pixel class đó, RLE theo hàng trong bbox, bắt đầu
  bằng số pixel 0), `frame`, `label_id`, `z_order: 0`, `group: 0`, `source: "auto"`, `occluded: false`, `outside: false`,
  `rotation: 0`, `attributes: []`. Giữ nguyên tags/tracks khác. Thêm 1 tag `auto_fix` cho frame, attribute `reason` =
  `rail:<px>;glare:<px>;gap:<px>` (chỉ các luật > 0, lấy từ `fix_log.csv`). PUT `/api/jobs/{id}/annotations`.
- Label tag `auto_fix` (màu `#00ffff`, attribute text `reason` mutable) được thêm vào project nếu chưa có (PATCH project labels).
- Kiểm lại sau PUT: GET job, dựng lại mask từng frame bị sửa (như `dump`) == file fixed (từng pixel); số tag `auto_fix` đúng.
  Assert round-trip encode→`c.decode` trong code.

### `isolate <project_id> <names.csv> <task_name> <images_dir> <labels_dir>`

- `names.csv`: `image,reason`. Tạo task `<task_name>` trong project chứa đúng các ảnh đó, mask lấy từ `labels_dir` (sẽ là thư
  mục `dump`), import như `cvat_qc_import` (Segmentation mask 1.1 qua `c.import_task` + verify có ẩn label tag), gắn tag
  `qc_reject` attribute `reason` = cột `reason`. Resume như `cvat_qc_import` (task đã có thì bỏ qua, task còn `PENDING` thì xóa
  làm lại).
- Trong task gốc chứa ảnh đó: đánh dấu frame là deleted (PATCH `/api/tasks/{id}/data/meta` với `deleted_frames` = cũ ∪ mới) —
  người dùng khôi phục được trong UI. Kiểm lại bằng GET meta.
- In link task mới `{BASE}/tasks/{id}`.

### Kiểm tra

- Tạo project tạm `qc_update_tmp` bằng `cvat_qc_import.py` với `--limit 2` (CSV `<qc>\qc_verdict.csv`), rồi: `dump` (so với label
  gốc: 0 khác); tạo 2 mask sửa giả (đổi một vùng), `push` → `dump` lại khớp mask sửa, tag `auto_fix` đúng, backup có; `isolate`
  1 ảnh → task mới đúng frame + tag, frame trong task gốc nằm trong `deleted_frames`. Xóa đúng project `qc_update_tmp`.
- Kiểm thứ tự đè shape của `dump` bằng export chính thức của CVAT: export task 106 (project 15, chỉ đọc) định dạng
  `Segmentation mask 1.1` (GET `/api/tasks/106/dataset/export?format=Segmentation mask 1.1&save_images=false` hoặc API export
  tương đương của bản CVAT đang chạy), so mask frame `add_B03_0038.jpg` (có shape chồng nhau) với mask `dump` dựng lại. Báo kết quả.
- Không chạy `push`/`isolate` trên project 15; controller chạy sau.
