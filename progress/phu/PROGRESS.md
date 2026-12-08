# Tiến độ — Chu Thiên Phú (fine-tune)

Nhánh `phu` · Mã owner `PHU` · Quy chế: README §0.2–0.3. Mục mới nhất ở trên cùng.

Tài liệu trong thư mục này:

| File | Nội dung |
|---|---|
| `train_history.csv` | Lịch sử train, mỗi phiên một dòng |
| `runs/<run_name>.md` | Log từng phiên: cấu hình, thay đổi, mọi chỉ số dạng bảng, ma trận dự đoán, hình, nhận xét |
| `benchmark.md` | Tốc độ, bộ nhớ, kích thước model, chi phí train |
| `archive/` | Notebook đã chạy kèm output của từng run |

## 2026-12-08
- Đã làm (làm giàu dữ liệu, chưa train): 500 ảnh đêm tổng hợp có mask 19 lớp, phần của Phu trong 1000 ảnh team chốt ngày 12-07. Spec: `docs/superpowers/specs/2026-12-08-night-synth-design.md`. Script: `scripts/synth_night.py`.
  - Cách làm: lấy ảnh BDD train ban ngày, dán 1–3 cụm xe hai bánh cắt từ ảnh train khác, rồi vẽ lại thành cảnh đêm bằng SDXL base 1.0 img2img + ControlNet canny SDXL mid (fp16). Nhãn là mask sau khi dán.
  - Ảnh nguồn chỉ lấy từ `splits/train.txt`, chia đôi theo sha1 của id: Phu 3302, người cùng làm 3198. Ảnh nguồn không trùng minival/test, có assert trong `export`.
  - Tham số: strength 0.65, cond 0.7, 25 bước, guidance 6.0, canny 100/200. Ảnh đầu vào được làm tối trước (gamma 2.2, ×0.5, RGB ×(0.85, 0.9, 1.1)). Không làm tối thì SDXL giữ nguyên màu ban ngày.
  - Tốc độ 17.1 s/ảnh trên RTX 3060. Tổng 707 lượt sinh (550 + 157 sinh lại), khoảng 3.4 h GPU.
- Kết quả: `synth_night/phu/images/phu_night_XXXX.jpg` + `labels/phu_night_XXXX_train_id.png` (500 ảnh, 1280×720), `provenance.jsonl` ghi nguồn, cụm dán, prompt, seed, tham số của từng ảnh. Thư mục `synth_night/` không commit.

  | Chỉ số (500 ảnh) | Giá trị |
  |---|---|
  | Độ sáng (xám trung bình) | 12.8–49.0, trung vị 25.8 (BDD đêm < 70) |
  | mIoU QC của B2 (chỉ để xếp hạng) | thấp nhất 0.288, trung vị 0.416; giữ 500/550 ảnh cao nhất |
  | Ảnh có traffic light / traffic sign | 433 / 465 |
  | Ảnh có rider / motorcycle / bicycle | 350 / 151 / 359 |
  | Ảnh có ít nhất một xe hai bánh | 412 |
  | Cụm đã dán | 523 lượt, 40 cụm khác nhau |

- Lỗi nhãn BDD gặp phải và cách xử lý:
  - Cả tán cây, bầu trời, mặt nhà bị gán `traffic light`/`traffic sign`. Loại ảnh nền có một vùng đèn/biển > 15000 px.
  - Ô tô bị gán `motorcycle`/`bicycle`, mảng mờ, bánh xe cận cảnh, cụm dính cột điện. Soát sheet các cụm, loại 15/55 cụm (`synth_night/phu/bank_reject.txt`), dán và sinh lại 157 ảnh.
- Hạn chế:
  - Ảnh trông giống chạng vạng hơn đêm hẳn, đèn đường ít khi sáng.
  - Diffusion đôi khi vẽ thêm vật không có trong mask. B2 không bắt được lỗi này; đã loại 1 ảnh, chưa soát hết 63 sheet.
  - 141 ảnh không dán được cụm nào, vì luật tỉ lệ chiều cao/khoảng cách tới đường chân trời [0.5, 2] chặn. Nới thành [0.4, 2.5] thì xe bay và xe khổng lồ quay lại.
  - Đường chân trời cố định ở 45% chiều cao ảnh nên tỉ lệ xe dán chỉ gần đúng.
- Việc tiếp theo: Phu soát 63 sheet `synth_night/phu/sheets/export_*.jpg` và ghi id ảnh lỗi vào `reject.txt`, rồi chạy lại `export`. Gửi `synth_night/sources_partner.txt` cho người cùng làm. Team quyết định cách trộn vào train.

## 2026-12-06
- Đã làm:
  - Queue headless dừng ngay sau PHUHR (lúc PHUOH vừa bắt đầu, chưa tạo file nào). Chạy lại lúc 11:30: PHUHR được bỏ qua vì đã có log phiên, queue chạy tiếp 3 run:
    - Run 4 `segformer_b1__gpu_12g__PHUOH`: loss `ce` → `ohem`, `base_short` 512, 20000 iter, 2.02 h.
    - Run 5 `segformer_b1__gpu_12g__PHULONG`: `max_iters` 20000 → 40000 (loss `ohem`, 512), 4.35 h.
    - Run 6 `segformer_b2__gpu_12g__PHU`: SegFormer-B2 (loss `ohem`, 512, 20000 iter), 4.53 h. Notebook eval thêm zero-shot B2 (`segformer_b2__zeroshot`, test mIoU 0.5048).
  - Viết nhận xét (mục 11) cho log phiên của PHUHR, PHUOH, PHULONG, B2. Cập nhật `benchmark.md`, `archive/README.md`, `results/leaderboard.csv`, `results/compare/` (8 run), nhật ký sai lệch trong `pipeline.md`.
- Kết quả / số liệu (chọn chỉ trên minival, lớn hơn hẳn mới thắng; test chỉ để báo cáo):
  - **`segformer_b2__gpu_12g__PHU` tốt nhất:** minival 0.5692, test 0.6327 (TTA 0.6410), mAP 0.7799. So với run 1: test +0.0260, mAP +0.0215. Lớp yếu tăng rõ (test IoU so với run 1): `wall` +0.1097, `traffic sign` +0.0639, `fence` +0.0629, `rider` +0.0573, `traffic light` +0.0537, `pole` +0.0449. Giá: train 4.53 h, suy luận 54.78 ms / 18.3 FPS (B1 khoảng 21 ms / 47 FPS).
  - PHUOH: minival 0.5506 > 0.5497 → queue chọn `ohem`. Chênh +0.0009 nằm trong nhiễu (test mIoU −0.0024, mAP −0.0152). User xác nhận vẫn giữ luật chọn, nên `ohem` được dùng cho PHULONG và B2.
  - PHULONG: minival 0.5490 < 0.5506 → giữ PHUOH. Minival tụt còn khoảng 0.528 ở iter 22000–24000 rồi hồi lại; gấp đôi số iter không vượt mức ~0.55 của B1.
  - Chi tiết: `runs/<run>.md` mục 11, `benchmark.md`, `results/leaderboard.csv`.
- Vướng mắc / cần team quyết:
  - Lớp `train` trên minival chỉ có 16 923 px GT (0.005%), IoU nhảy từ 0 đến 0.26 giữa các run (PHUW 0.26, PHUOH 0.16, PHU 0.14, PHULONG và B2 0). Bỏ `train` ra thì cả ba quyết định trên B1 đảo ngược: PHUHR thắng (+0.0031), PHUOH thua (−0.0002), PHULONG thắng (+0.0070). Đề xuất báo kèm minival mIoU bỏ `train` khi so hai run; chưa đổi luật.
  - SegFormer-B2 là một dòng khác trong MENU (`pipeline.md` §4). README §0.3 quy định mỗi người một model, nên cần thống nhất với Nam, Việt Anh và ghi vào bảng nhận model.
  - Tên run dùng hậu tố thí nghiệm (`PHUHR`, `PHUOH`, `PHULONG`) ở vị trí mã owner, nên cột `owner` của `results/leaderboard.csv` và mục "Owner" của log phiên ghi `PHUHR`... thay vì `PHU`. Cần quy ước đặt tên khi một người có nhiều thí nghiệm.
- Việc tiếp theo: dùng `segformer_b2__gpu_12g__PHU` làm run chính sau khi thống nhất model với team. Có thể thử B2 train dài hơn (minival còn tăng ở iter cuối), B2 với `ce` để tách phần đóng góp của `ohem`, hoặc ensemble B2 với PHUHR (720, mạnh ở vật mảnh). `train` vẫn IoU = 0 ở mọi run: chờ dữ liệu của Thư.

## 2026-12-05
- Đã làm:
  - Run 2 `segformer_b1__gpu_12g__PHUW`: loss `ce_weighted`, 20000 iter, 1.94 h.
  - Thêm mAP theo pixel vào `src/metrics.py` / `src/evaluate.py` (histogram 1000 bin, có test). Eval lại zero-shot, PHU, PHUW: mIoU cũ khớp hoàn toàn, có thêm mAP.
  - `scripts/benchmark.py` (latency, FPS, bộ nhớ, tham số) và `scripts/report_run.py` (sinh log phiên dạng bảng + ma trận dự đoán + đường PR + đường train).
  - Leaderboard thêm cột `map_test`. `src/train.py` thêm thanh tiến độ và bộ đếm epoch.
  - README quy chế (phân công, log train, QC) nằm trên `main`, không merge vào `phu`.
  - Notebook: hàm `run()` vẽ mỗi epoch một thanh tiến độ tự cập nhật; bước 10 mới chạy benchmark, sinh log phiên và ghi `train_history.csv`. Chạy thử run `TEST` (1700 iter, 3 epoch) qua notebook: chạy đúng, đã xoá kết quả run thử.
  - Archive notebook đã chạy của PHU và PHUW vào `archive/`; notebook trong repo để trống output.
  - Thêm loss `ohem` (`src/models.py` hàm `ohem_ce`; khoá `ohem_thresh`, `ohem_min_kept` trong `configs/models/segformer_b*.yaml`; `tests/test_core.py` thêm `test_ohem`). Cách tính: `pipeline.md`, nhật ký sai lệch.
  - Tối: chạy queue 4 thí nghiệm để cải thiện model mà không đổi dữ liệu. Queue chạy headless (nbclient chạy `notebooks/train_gpu_local.ipynb` một lần mỗi run), chọn cấu hình chỉ trên minival, lớn hơn hẳn mới thắng. Run 3 `segformer_b1__gpu_12g__PHUHR`: `base_short` 512 → 720 (eval cũng ở 720), 20000 iter, 1.87 h, xong lúc 00:03 ngày 06/12.
- Kết quả / số liệu:
  - Run 2 test mIoU 0.5861, mAP 0.7569, **kém run 1** (0.6066 / 0.7584). Chi tiết: `runs/segformer_b1__gpu_12g__PHUW.md`.
  - Run 3 (PHUHR): minival 0.5460 < 0.5497 → giữ 512. Chênh gần như toàn bộ do lớp `train` trên minival (0.136 → 0.008, chỉ 16 923 px GT); bỏ `train` ra thì 720 nhỉnh hơn +0.0031. Test 0.6082 (+0.0016), mAP 0.7717 (+0.0133), TTA 0.6118 (−0.0041). 720 giúp vật mảnh (`pole` +0.0747, `traffic sign` +0.0504) nhưng hại vật lớn và xe (`bicycle` −0.0691, `motorcycle` −0.0515); suy luận 35.45 ms / 28 FPS so với 21.26 ms / 47 FPS. Chi tiết: `runs/segformer_b1__gpu_12g__PHUHR.md`.
- Vướng mắc / cần team quyết:
  - `src/metrics.py`, `src/evaluate.py` là file dùng chung, đã đổi để thêm mAP. Định dạng cũ giữ nguyên; `per_class_*.csv` thêm cột `ap`; có thêm file `ap_hist_*.npy`.
  - `train` IoU = 0 ở cả hai run: cần dữ liệu thêm (Thư, ưu tiên P1).
- Việc tiếp theo: giữ `ce`; chờ lô dữ liệu Release đầu tiên để train trên `data_v1`; cân nhắc train dài hơn 20000 iter (minival còn tăng). Queue chạy tiếp PHUOH (`ohem`), PHULONG (40000 iter), SegFormer-B2.

## 2026-12-04
- Đã làm: run 1 `segformer_b1__gpu_12g__PHU` (loss `ce`, 20000 iter, 2.0 h) trên RTX 3060, profile `gpu_12g`; baseline zero-shot; ensemble code (`src/ensemble.py`).
- Kết quả / số liệu: test mIoU 0.6066 (TTA 0.6159), +0.1389 so với baseline 0.4677. Chi tiết: `runs/segformer_b1__gpu_12g__PHU.md`.
- Vướng mắc / cần team quyết: warmup đang cố định 1500 iter (pipeline.md, nhật ký sai lệch).
- Việc tiếp theo: thử `ce_weighted` cho class thiểu số.
