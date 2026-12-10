# Visualize Handoff — báo cáo phân bố class (IDD → BDD100K-19)

Tài liệu giao việc cho agent (hoặc người) làm phần **visualize báo cáo**. Đọc hết trước khi code.

Trạng thái nền: `IDD_B001` (40 mẫu, D-028) và `IDD_B002` (500 mẫu, quota rare-class, D-032) đã harmonize; report dạng bảng + 4 chart cơ bản đã có trong `outputs/reports/`. Tất cả dữ liệu là `unreviewed`, `qc_approved=false`. Visualize là **mô tả**, không phải QC.

## 1. Mục tiêu

Tạo bộ hình/báo cáo trực quan, tái lập được, trả lời 4 câu hỏi:

1. Mỗi class (19 class, nhấn 4 target) chiếm bao nhiêu pixel và có mặt trong bao nhiêu ảnh?
2. Object target to/nhỏ thế nào trên từng ảnh (phân bố, không chỉ trung bình)?
3. Các target đi cùng nhau ra sao (co-occurrence)?
4. Quota (D-032) đã thay đổi gì so với class-blind và so với B001?

Kèm 1 phần chất lượng batch: padding, ignore, 4 mẫu `warning`.

## 2. Input (chỉ đọc)

| File | Dùng cho |
|---|---|
| `outputs/reports/<ID>/class_pixel_stats.csv` | Pixel/presence 19 class (Câu 1) |
| `outputs/reports/<ID>/target_class_stats.csv` | intended vs present, objects survived/lost/occluded |
| `outputs/reports/<ID>/target_cooccurrence.csv` | Ma trận co-occurrence 4×4 (Câu 3) |
| `outputs/reports/<ID>/report_summary.json` | status_counts, ignore_breakdown, mismatches |
| `outputs/batches/<ID>/validation_report.csv` | Per-sample: cột `<class>_px_output`, `<class>_px_native`, `padding_ratio`, `final_ignore_pixel_ratio`, `validation_status`, `warnings` (Câu 2, chất lượng) |
| `outputs/reports/selections_idd_b002_compare/selection_class_table.csv`, `selection_cooccurrence.csv` | So sánh class-blind vs quota (Câu 4) |

`<ID>` = `IDD_B001`, `IDD_B002`. **Không** tính lại từ mask nếu CSV đã có số; nếu cần số mới thì thêm vào `profiler/report.py` (có test), đừng tính riêng trong script vẽ.

Định nghĩa chính (theo `report.py`):
- `samples_present` / `presence_rate`: số / tỉ lệ ảnh có ≥1 pixel class trong **output mask**.
- `share_of_labeled_output`: pixel class / tổng pixel có nhãn (bỏ 255).
- `share_of_image_area_excl_padding`: pixel class / diện tích ảnh không tính padding letterbox.
- `mean_/median_px_per_present_sample`: chỉ tính trên ảnh có class.
- `intended_samples`: class có trong `matched_classes` (mức annotation); `intended_but_absent`: có polygon nhưng 0 pixel ở output.

## 3. Hình cần làm

| # | Hình | Ghi chú bắt buộc |
|---|---|---|
| V1 | Pixel share 19 class (bar ngang) | Trục log; 4 target tô màu riêng; class = 0 (`terrain`, `train`) vẫn hiện với nhãn "0", không bỏ |
| V2 | Presence: intended vs present_in_output theo target | Ghi số trên cột |
| V3 | Phân bố px/ảnh của target (box/violin + strip) | Trục log; **chỉ ảnh có class**; ghi n trên mỗi hộp; không vẽ giá trị giả cho class rỗng |
| V4 | Heatmap co-occurrence 4×4 | Số tuyệt đối trong ô; tùy chọn bản chuẩn hóa theo hàng (ghi rõ) |
| V5 | Class-blind vs quota vs pool | Số ảnh mỗi target; nói rõ đây là mức annotation, không phải pixel |
| V6 | B001 vs B002 | Dùng tỉ lệ (presence_rate, share), không dùng số tuyệt đối vì n khác nhau (40 vs 500) |
| V7 | Chất lượng: histogram `padding_ratio`, `final_ignore_pixel_ratio`; bảng 4 mẫu `warning` | Bảng chỉ có sample_id + lý do, không có ảnh |

Kèm 1 trang tổng hợp (`VISUAL_REPORT.md`, tùy chọn thêm HTML tĩnh) nhúng các hình + 3–5 câu kết luận có số liệu.

## 4. Quy tắc (không được vi phạm)

1. **Không có pixel IDD** trong bất kỳ output nào: không ảnh, mask, preview, contact sheet, crop, thumbnail. Chỉ chart thống kê. Lý do: EULA IDD clause 2 cấm phân phối dataset hoặc bản sửa đổi; chart của bạn sẽ được ship (xem `outputs/ship/`).
2. Không đọc `native/`, `dataset/`, `source/`, `previews/` của batch. Không ghi gì vào `outputs/batches/`.
3. Output: `outputs/reports/<ID>/viz/` (hoặc `--out`); chạy lại không nhân đôi file; không ghi đè ngoài thư mục output.
4. Deterministic: không random; nếu dùng jitter cho strip plot thì seed cố định.
5. `matplotlib` là optional (giống `report.py`): thiếu thì báo cảnh báo rõ ràng, phần bảng vẫn chạy.
6. Mọi hình có tiêu đề, đơn vị, n, nguồn (`IDD_B002`, mapping `idd_to_bdd100k19@v2`), và chân trang *"Descriptive only. Not QC approval."*
7. Màu thân thiện mù màu (ví dụ palette `tab10` hoặc Okabe-Ito), cố định 1 màu cho mỗi target ở mọi hình.

## 5. Cách triển khai đề xuất

- Module mới `profiler/viz.py` + CLI `python -m profiler viz --report-dir outputs/reports/IDD_B002 --batch-dir outputs/batches/IDD_B002 [--compare-dir ...] [--out ...]`, có `--help`.
- Chỉ đọc CSV/JSON có sẵn; tái dùng hằng số `BDD19`, `TARGET_IDS` từ `profiler/report.py`.
- Test trong `tests/test_viz.py` dùng CSV nhỏ tự tạo (fixture), không cần dữ liệu IDD thật.
- Cập nhật `README.md` (lệnh, output, giới hạn) và `logs/WORK_LOG.md`.

## 6. Acceptance criteria

- [ ] Chạy được trên `IDD_B001`, `IDD_B002`, `selections_idd_b002_compare`; exit 0.
- [ ] Số trên hình khớp CSV (assert trong code, ví dụ tổng presence = `target_class_stats.csv`).
- [ ] Kiểm tra: output không có file nào ngoài `.png/.svg/.csv/.json/.md/.html`; không có file nào đọc từ thư mục pixel của batch.
- [ ] `python -m unittest discover -s tests` OK (hiện 64 tests).
- [ ] README có lệnh copy-paste đã chạy thật.

## 7. Lưu ý đã biết (đừng "sửa" bằng hình)

- B002 **không đại diện** phân bố gốc IDD (quota traffic_light/bicycle ≥125). Ghi rõ trên V1/V5/V6.
- traffic_light và bicycle rất nhỏ: median ~596 và ~584 px/ảnh ở 1280×720. Đây là phát hiện, không phải lỗi.
- 4 warning `intended_class_lost` (bicycle ×3: `164__377058`, `48__167027`, `85__041126`; traffic_light ×1: `32__463476`): bị polygon sau đè khi rasterize.
- `terrain`, `train` = 0 pixel trong B002 (theo mapping v2).
- `batch_summary.json` còn câu license cũ "License status remains unresolved" (hardcode `profiler/batch.py:573`); D-031 mới là đúng. Không trích câu này vào báo cáo.
- Padding letterbox: ~1.8% output; ignore trong ảnh: ~16.5%.

## 8. Lệnh bắt đầu

```bash
cd data_profiler
PY=../Projects/.venv/bin/python
$PY -m profiler report --help
cat outputs/reports/IDD_B002/REPORT.md
head -1 outputs/batches/IDD_B002/validation_report.csv | tr ',' '\n' | grep '_px_output'
```
