# Tiến độ — Chu Thiên Phú (fine-tune)

Nhánh `phu` · Mã owner `PHU` · Quy chế: README §0.2–0.3. Mục mới nhất ở trên cùng.

Tài liệu trong thư mục này:

| File | Nội dung |
|---|---|
| `train_history.csv` | Lịch sử train, mỗi phiên một dòng |
| `runs/<run_name>.md` | Log từng phiên: cấu hình, thay đổi, mọi chỉ số dạng bảng, ma trận dự đoán, hình, nhận xét |
| `benchmark.md` | Tốc độ, bộ nhớ, kích thước model, chi phí train |
| `archive/` | Notebook đã chạy kèm output của từng run |

## 2026-12-05
- Đã làm:
  - Run 2 `segformer_b1__gpu_12g__PHUW`: loss `ce_weighted`, 20000 iter, 1.94 h.
  - Thêm mAP theo pixel vào `src/metrics.py` / `src/evaluate.py` (histogram 1000 bin, có test). Eval lại zero-shot, PHU, PHUW: mIoU cũ khớp hoàn toàn, có thêm mAP.
  - `scripts/benchmark.py` (latency, FPS, bộ nhớ, tham số) và `scripts/report_run.py` (sinh log phiên dạng bảng + ma trận dự đoán + đường PR + đường train).
  - Leaderboard thêm cột `map_test`. `src/train.py` thêm thanh tiến độ và bộ đếm epoch.
  - README quy chế (phân công, log train, QC) nằm trên `main`, không merge vào `phu`.
  - Notebook: hàm `run()` vẽ mỗi epoch một thanh tiến độ tự cập nhật; bước 10 mới chạy benchmark, sinh log phiên và ghi `train_history.csv`. Chạy thử run `TEST` (1700 iter, 3 epoch) qua notebook: chạy đúng, đã xoá kết quả run thử.
  - Archive notebook đã chạy của PHU và PHUW vào `archive/`; notebook trong repo để trống output.
- Kết quả / số liệu: run 2 test mIoU 0.5861, mAP 0.7569, **kém run 1** (0.6066 / 0.7584). Chi tiết: `runs/segformer_b1__gpu_12g__PHUW.md`.
- Vướng mắc / cần team quyết:
  - `src/metrics.py`, `src/evaluate.py` là file dùng chung, đã đổi để thêm mAP. Định dạng cũ giữ nguyên; `per_class_*.csv` thêm cột `ap`; có thêm file `ap_hist_*.npy`.
  - `train` IoU = 0 ở cả hai run: cần dữ liệu thêm (Thư, ưu tiên P1).
- Việc tiếp theo: giữ `ce`; chờ lô dữ liệu Release đầu tiên để train trên `data_v1`; cân nhắc train dài hơn 20000 iter (minival còn tăng).

## 2026-12-04
- Đã làm: run 1 `segformer_b1__gpu_12g__PHU` (loss `ce`, 20000 iter, 2.0 h) trên RTX 3060, profile `gpu_12g`; baseline zero-shot; ensemble code (`src/ensemble.py`).
- Kết quả / số liệu: test mIoU 0.6066 (TTA 0.6159), +0.1389 so với baseline 0.4677. Chi tiết: `runs/segformer_b1__gpu_12g__PHU.md`.
- Vướng mắc / cần team quyết: warmup đang cố định 1500 iter (pipeline.md, nhật ký sai lệch).
- Việc tiếp theo: thử `ce_weighted` cho class thiểu số.
