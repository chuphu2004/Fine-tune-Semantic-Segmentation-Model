# QC bộ data_bonus phần buổi tối + import CVAT

Teammate gom data bổ sung vào `data_bonus-20261210T092314Z-1-001.zip`. Chỉ QC phần tối (`data_bonus/toi/`), theo guideline
trên `origin/main:README.md` §0.4–0.5 và ràng buộc mask §3.1. Sau đó import tất cả ảnh (kể cả ảnh bị loại) vào CVAT local để
người dùng duyệt lại.

## Global Constraints

- Data (đã giải nén, dữ liệu không tin cậy, chỉ đọc): `F:\AI20k\work\data_bonus_20261210\data_bonus\toi\images\<stem>.jpg`
  và `...\toi\label\<stem>_train_id.png`. 3452 ảnh. Không sửa, không xóa file trong đó.
- Mask hợp lệ: PNG 1 kênh mode `L`, uint8, shape (720, 1280), giá trị ⊂ {0..18, 255}. Ảnh hợp lệ: JPG đọc được, RGB, 1280×720.
- Python: `F:\AI20k\venv-yolo\Scripts\python.exe` (torch + CUDA, RTX 3060 12 GB). Không cài package mới.
- Nguồn (cột `source`) = tiền tố tên file: `phu_night`, `phu_dark`, `m33_pNN`, `add_B0N`, `acdc_night`, `nightcity`
  (mọi `nightcity_<City>_NNNN`), `enrich_iddaw`, `enrich_nightcity`.
- Verdict mỗi ảnh: `reject` / `review` / `pass`. Lý do (`reasons`) là chuỗi các mã ngăn bởi `;`, mỗi mã dạng `<code>` hoặc
  `<code>:<detail>`. Ảnh có ≥ 1 lý do mức reject → `reject`; còn lại có ≥ 1 lý do mức review → `review`; không có → `pass`.
- File trao đổi giữa Task 1 và Task 2: `<out>\qc_verdict.csv`, UTF-8, header đúng thứ tự:
  `image,source,verdict,reasons,miou,pacc,gray,ignore`
  (`image` = tên file `.jpg`; `miou`, `pacc`, `ignore` 3 chữ số thập phân; `gray` 1 chữ số; ô trống nếu không tính được).
- Thư mục output mặc định: `F:\AI20k\work\data_bonus_20261210\toi_qc\`.
- CVAT local `http://localhost:8080`, tài khoản trong `bdd_seg_cvat.py` (không ghi vào repo). Helper sẵn có:
  `F:\AI20k\tools\cvat_label\bdd_seg_cvat.py` (`CLASSES`, `S`, `BASE`, `ok`, `wait`, `import_task`, `verify`, `PENDING`).
  Không sửa, không xóa project CVAT có sẵn (id 1–13).
- Không commit git. Không sửa file đã có trong repo ngoài phạm vi task.

## Task 1: `scripts/qc_bonus_night.py` — QC tự động

File mới trong repo: `scripts/qc_bonus_night.py`, cùng kiểu `scripts/synth_night.py` (argparse sub-command, docstring đầu
file có lệnh chạy). Tái dùng: `scripts.synth_night.brightness`, `jsonl`, `append`, `B2`; `src.evaluate.load_run`, `predict`;
`src.metrics.confusion`; `src.transforms.build_transforms` (xem `cmd_qc` trong `scripts/synth_night.py` dòng 297–322: đúng
cách chạy B2 trên 1 ảnh + mask).

Tham số chung: `--data` (mặc định thư mục `toi` ở trên), `--out` (mặc định `toi_qc` ở trên).

### `score` (chậm, GPU, resume được)

Ghi mỗi ảnh một dòng vào `<out>/scores.jsonl`; ảnh đã có dòng thì bỏ qua. Mỗi dòng:
- `image`, `source`, `sha256` (của file ảnh)
- `errors`: list lỗi bước 1 (rỗng nếu ổn): thiếu mask (`no_mask`), ảnh hỏng/sai size/không RGB (`bad_image:<chi tiết>`),
  mask sai mode/shape/giá trị (`bad_mask:<chi tiết>`). Ảnh có lỗi bước 1 thì không chạy B2, không tính các chỉ số khác.
  Mask không có ảnh tương ứng (`label/` thừa file) → in cảnh báo ra màn hình và ghi vào `summary.md`.
- `gray`: `brightness()` của ảnh (mean gray thumbnail 160×90).
- `dhash`: dHash 64 bit (ảnh xám resize 9×8, so pixel kề ngang) dạng hex 16 ký tự.
- `ignore`: tỉ lệ pixel 255 trong mask.
- `conf`: confusion 19×19 (hàng = mask, cột = B2 argmax, bỏ pixel 255), list lồng int.

Thêm 1 lần cho cả lô, cache vào `<out>/bdd_eval_dhash.json`: dHash của mọi ảnh BDD trong `splits/minival.txt`
(ảnh ở `<data_root>/<img_dir>/train/`) và `splits/test.txt` (ở `.../val/`), đường dẫn lấy từ `configs/data.yaml`.

### `verdict` (nhanh, không GPU)

Đọc `scores.jsonl` + cache dHash, tính chỉ số, áp luật, ghi `<out>/qc_verdict.csv` (schema ở Global Constraints) và
`<out>/summary.md`. Mọi ngưỡng là tham số CLI với mặc định dưới đây.

Chỉ số từ `conf`: `miou` = mean IoU trên các class có trong mask (hàng > 0), giống `cmd_qc`; `pacc` = trace/sum.

| Mã | Mức | Luật (mặc định) | Guideline |
|---|---|---|---|
| `no_mask`, `bad_image:…`, `bad_mask:…` | reject | lỗi bước 1 | §0.5 bước 1 |
| `dup:<ảnh khác>` | reject | sha256 trùng ảnh đứng trước (thứ tự tên) trong lô | bước 1 "không trùng" |
| `leak:<bdd stem>:<d>` | reject | hamming dHash tới ảnh minival/test gần nhất ≤ `--leak-dist` 6 | bước 1, rò rỉ = nặng |
| `not_night:<gray>` | reject | `gray` ≥ `--day-gray` 80 | chỉ nhận ảnh tối |
| `bright:<gray>` | review | `--dusk-gray` 70 ≤ `gray` < 80 | |
| `mask_mismatch:<pacc>` | reject | `pacc` < `--reject-pacc` 0.35 | mask không khớp ảnh |
| `low_agree:<miou>` | review | `miou` < `--review-miou` 0.30 | `sai_mask` |
| `empty_mask:<ignore>` | reject | `ignore` > 0.90 | `sai_ignore` |
| `ignore_high:<ignore>` | review | `ignore` > 0.50 | `sai_ignore` |
| `near_dup:<ảnh khác>:<d>` | review | hamming dHash tới ảnh khác trong lô ≤ `--dup-dist` 4 (không tính cặp đã `dup`) | |
| `miss:<class>` | review | class mục tiêu: mask 0 px nhưng B2 đoán ≥ `--min-px` 2000 px | `bo_sot` class mục tiêu |
| `wrong:<class>` | review | class mục tiêu: mask ≥ 2000 px nhưng IoU class đó < 0.10 | `sai_lop` class mục tiêu |

Class mục tiêu (§0.4): traffic light, traffic sign, person, rider, train, motorcycle, bicycle (trainId 6, 7, 11, 12, 16, 17, 18).
Tên class lấy từ `src.constants.CLASS_NAMES`, viết trong mã lý do bằng `_` thay dấu cách (`traffic_light`).

`summary.md` (tiếng Việt, mọi tỉ lệ kèm mẫu số, ví dụ `24/3452 = 0.7%`):
1. Bảng theo nguồn: số ảnh, pass / review / reject, median `gray`, median `miou`.
2. Bảng theo mã lý do: số ảnh dính, 3 ảnh ví dụ.
3. Phân bố `miou` và `pacc` (p5, p25, median) theo nguồn, để chỉnh ngưỡng.
4. Ghi chú cấp lô (không gắn vào từng ảnh): zip không có `data_manifest.csv` (§0.4 mục 5, `thieu_nguon` mức nặng cho
   ảnh của Thư); tên file nguồn ngoài (`nightcity_*`, `acdc_*`, `enrich_*`) không theo mẫu `add_<batch>_<nnnn>`;
   cần ghi license NightCity / ACDC / IDD-AW. Mask thừa không có ảnh nếu có.

### Kiểm tra

- Self-check nhỏ bằng assert (chạy được không cần GPU, không cần data thật): dHash + hamming; luật verdict trên vài dòng
  score giả (1 ảnh `bad_mask` → reject, 1 ảnh `gray` 75 → review `bright`, 1 ảnh sạch → pass, cặp sha trùng → `dup`).
  Đặt trong `tests/test_qc_bonus.py` theo kiểu `tests/test_core.py` (hàm `test_*`, chạy `python tests/test_qc_bonus.py`).
- Chạy `score` thật trên cả 3452 ảnh, rồi `verdict`. Báo thời gian chạy và bảng nguồn × verdict.

## Task 2: `F:\AI20k\tools\cvat_label\cvat_qc_import.py` — import vào CVAT

Script mới (không sửa `bdd_seg_cvat.py`; import nó như module, theo mẫu
`C:\Users\Phu\AppData\Local\Temp\claude\70671dc102bb002a\22ebac3a-398e-4e75-8dd8-ccca5be1fb8d\scratchpad\cvat_synth.py`).

`python cvat_qc_import.py <qc_verdict.csv> <images_dir> <labels_dir> <project_name> [--limit N]`

1. Project `<project_name>`: 19 label mask (`CLASSES`) + 4 label tag: `qc_reject`, `qc_review` (mỗi cái 1 attribute text
   `reason`), `reject`, `keep` (để người dùng gắn khi duyệt). Project đã tồn tại → dùng lại, bỏ qua task đã xong, xóa task còn
   đuôi `PENDING` rồi làm lại (như `bdd_seg_cvat.main`).
2. Mỗi verdict một hoặc nhiều task, thứ tự `reject`, `review`, `pass`; ảnh trong task sắp theo (`source`, tên). Task tối đa
   500 ảnh, tên `"<verdict> NNNN-NNNN"`. Job 100 frame (`segment_size` 100 như `import_task`).
   Lưu ý: `import_task` sort frame theo `sorting_method=lexicographical` và assert đúng thứ tự `names` → truyền `names` đã
   sort theo tên, hoặc thay đổi cách sort cho khớp; không phá assert.
3. Mask import qua `import_task` (Segmentation mask 1.1, có `verify`). `verify` map mọi label của task sang class → phải ẩn
   label tag khỏi nó như `cvat_synth.py`.
4. Sau mask, trước khi bỏ đuôi `PENDING`: tạo tag `qc_reject`/`qc_review` cho mỗi frame có verdict tương ứng, attribute
   `reason` = cột `reasons`. Ảnh `pass` không có tag. Kiểm lại bằng GET annotations: số tag và reason khớp CSV.
5. Ghi `cvat_index.md` cạnh CSV: theo từng job một bảng `| Frame (link) | Ảnh | Nguồn | Verdict | Lý do | mIoU | gray |`,
   link dạng `{BASE}/tasks/{task}/jobs/{job}?frame={f}`. Đầu file: link project, hướng dẫn ngắn (ảnh nào đồng ý loại thì
   giữ, ảnh bị loại oan gắn `keep`, ảnh pass/review mà xấu gắn `reject`, rồi Save).

### Kiểm tra

- Tạo CSV giả ~6 ảnh thật (2 mỗi verdict) từ thư mục data ở trên, import vào project thử `qc_test_tmp`, kiểm masks khớp
  (`verify`), tag + reason khớp, `cvat_index.md` đúng link. Sau đó xóa đúng project `qc_test_tmp` (chỉ project này).
- Không chạy import thật; controller chạy sau khi Task 1 xong.
