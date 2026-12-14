# IDD_SHIP_v1 — IDD → BDD100K-19 batch metadata (IDD_B001, IDD_B002)

> ⚠️ **License (đọc trước khi dùng).** Gói này **không chứa ảnh hay mask của IDD**. EULA của Indian Driving Dataset cấm phân phối dataset hoặc bản đã chỉnh sửa (ảnh resize, mask đã chuyển đổi cũng tính).
> Mỗi người dùng phải **tự tạo tài khoản IDD tại <https://idd.insaan.iiit.ac.in/>, tự chấp nhận license**, rồi tự tải `idd-segmentation.tar.gz`. Không nhận archive hay batch ảnh từ người khác.
> Chỉ dùng cho mục đích **non-commercial** (dùng thương mại phải mua license riêng) và phải **trích dẫn IDD** trong mọi sản phẩm sử dụng dữ liệu. Bản EULA đã lưu: `docs/licenses/IDD_LICENSE.txt`.

## Gói này có gì

| Thư mục / file | Nội dung |
|---|---|
| `profiler/`, `tests/`, `requirements.txt` | Tool CLI (`python -m profiler ...`) và unit test |
| `configs/` | Source config IDD/BDD và mapping `idd_to_bdd100k19_v2.yaml` |
| `outputs/selections/idd_inspection/` | Manifest IDD_B001 (40 mẫu train, seed 17) |
| `outputs/selections/idd_b002_quota/` | Manifest IDD_B002 (500 mẫu train, seed 18, quota traffic_light ≥125, bicycle ≥125) + `subsample_note.json` |
| `outputs/batches/IDD_B00x/` | **Chỉ metadata**: `manifest.csv` (đường dẫn + SHA-256 từng file), `validation_report.csv` (pixel stats), `batch_summary.json`, `batch_config.yaml`, `class_mapping.yaml` |
| `outputs/reports/` | Báo cáo phân bố class: `REPORT.md`, CSV, biểu đồ PNG (chỉ là chart, không có ảnh IDD) |
| `outputs/harmonize_crosscheck/report.json` | Evidence so khớp rasterize với label chính thức (8 mẫu, chỉ số liệu); unit test dùng file này |
| `visualize-handoff.md` | Hướng dẫn cho agent/người làm visualize báo cáo |
| `IDD_DATA_PROFILING_REPORT.md` | Báo cáo tổng hợp profiling, selection và harmonization (mô tả, không phải QC) |
| `ENVIRONMENT.md`, `requirements-lock.txt` | Môi trường đã dùng để sinh batch (kèm mức bằng chứng) và lock phiên bản |
| `verify_reproduction.py` | So manifest dựng lại với manifest gốc theo `sample_id` (5 cột SHA-256) |

Kết quả: IDD_B001 40/40 valid; IDD_B002 496 valid + 4 warning, 0 invalid. Tất cả đều `unreviewed`, `qc_approved=false`, `training_ready=false` — **chưa phải dữ liệu đã QC**.

## Cài đặt

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt "matplotlib>=3.7"   # matplotlib chỉ cần cho chart
# hoặc đúng phiên bản đã dùng sinh batch: pip install -r requirements-lock.txt (xem ENVIRONMENT.md)
python -m unittest discover -s tests                # kiểm tra tool
```

## 1. Xem / vẽ lại báo cáo (không cần dữ liệu IDD)

```bash
python -m profiler report --batch-dir outputs/batches/IDD_B002 --out outputs/reports/IDD_B002_regen
```

Đọc `outputs/reports/<batch>/REPORT.md`. Muốn làm visualize mới: xem `visualize-handoff.md`.

## 2. Dựng lại ảnh + mask (cần archive IDD của chính bạn)

1. Tạo tài khoản IDD, chấp nhận license, tải `idd-segmentation.tar.gz` (~19.9 GB).
2. Đặt file vào thư mục gốc của gói này (cạnh `README.md`). Config đọc `archive: ../../idd-segmentation.tar.gz` tính từ `configs/sources/`.
3. (Nên làm) kiểm tra archive đúng bản: `shasum -a 256 idd-segmentation.tar.gz` phải bằng `archive_sha256` trong `outputs/batches/IDD_B001/batch_config.yaml`.
4. Dry-run rồi execute. Ghi vào `outputs/rebuilt` để không đè metadata đi kèm:

```bash
# IDD_B001 (40 mẫu, ~1.5 phút)
python -m profiler harmonize \
  --config configs/sources/idd_segmentation.yaml \
  --manifest outputs/selections/idd_inspection/selected_candidate_manifest.csv \
  --mapping configs/mappings/idd_to_bdd100k19_v2.yaml \
  --batch-id IDD_B001 --out outputs/rebuilt --dry-run
# kiểm tra output dry-run (sufficient: true, không có missing/unsafe), rồi chạy lại với --execute

# IDD_B002 (500 mẫu, ~1.2 GB đọc, cần ~4.2 GB trống): như trên, đổi
#   --manifest outputs/selections/idd_b002_quota/selected_candidate_manifest.csv --batch-id IDD_B002

python -m profiler validate-batch --batch-dir outputs/rebuilt/IDD_B001   # exit 0 = ổn
```

Output mỗi batch: `dataset/images` + `dataset/masks` (1280x720, BDD trainId, ignore 255), `native/`, `source/`, `previews/`.

## 3. Xác nhận bản dựng lại khớp bản gốc

- `validate-batch` kiểm tra file, hash, kích thước và label value.
- So hash với metadata đi kèm: cột `image_sha256` / `mask_sha256` của `outputs/rebuilt/<batch>/manifest.csv` phải trùng `outputs/batches/<batch>/manifest.csv`.
- `SHA256SUMS.txt` kiểm tra toàn bộ gói: `shasum -a 256 -c SHA256SUMS.txt`.
- `verify_reproduction.py` so `manifest.csv` dựng lại với manifest gốc theo `sample_id`: báo mẫu thiếu/thừa/trùng và so 5 hash (source image, annotation, native mask, harmonized image, harmonized mask). Chỉ đọc, chỉ dùng thư viện chuẩn. Chạy sau `validate-batch`:

```bash
python verify_reproduction.py \
  --expected outputs/batches/IDD_B001/manifest.csv \
  --actual   outputs/rebuilt/IDD_B001/manifest.csv      # thêm --json để xem toàn bộ chi tiết
# exit 0 = khớp hoàn toàn; 1 = thiếu/thừa/trùng mẫu hoặc lệch hash (hash rỗng cũng tính là lệch); 2 = lỗi input
```

**Mức tái lập hiện có bằng chứng** (chi tiết: `ENVIRONMENT.md` §3):

| Mức | IDD_B001 | IDD_B002 |
|---|---|---|
| A. Metadata consistency (gói = output gốc) | VERIFIED | VERIFIED |
| B. Same-machine reproducibility | VERIFIED theo log (2026-12-09) | NOT TESTED |
| C. Cross-machine reproducibility | NOT TESTED | NOT TESTED |

## Giới hạn

- Chỉ split **train**; val/test bị chặn theo policy.
- Quota tính theo annotation (`matched_classes`), không theo pixel nhìn thấy; 4 mẫu warning của IDD_B002 có lý do trong `validation_report.csv`.
- Đường dẫn máy cá nhân trong `batch_config.yaml` / `batch_summary.json` đã được rút về tên file tương đối; tên tài khoản trong `IDD_LICENSE.txt` đã được ẩn.
- Chưa kiểm chứng tái lập trên máy khác; phiên bản thư viện là INFERRED (batch không ghi version) — xem `ENVIRONMENT.md`.
- Gói này không phải QC approval hay bản release M33.
