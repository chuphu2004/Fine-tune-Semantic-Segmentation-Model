# Tiến độ — Chu Thiên Phú (fine-tune)

Nhánh `phu` · Mã owner `PHU` · Quy chế: README §0.2–0.3. Mục mới nhất ở trên cùng.

Tài liệu trong thư mục này:

| File | Nội dung |
|---|---|
| `train_history.csv` | Lịch sử train, mỗi phiên một dòng |
| `runs/<run_name>.md` | Log từng phiên: cấu hình, thay đổi, mọi chỉ số dạng bảng, ma trận dự đoán, hình, nhận xét |
| `benchmark.md` | Tốc độ, bộ nhớ, kích thước model, chi phí train |
| `archive/` | Notebook đã chạy kèm output của từng run |

## 2026-12-13
- Đã làm: chạy hàng đợi qua đêm 12-12 → 12-13 gồm `PHUBNREALMSI`, `PHUBNREALS2` (seed 2), `PHUBNREALNOSYN` và `PHUBNREALS3` (seed 3). Sau đó:
  - ensemble 3 seed của REAL (`results/ensemble__b2_real_seeds/`);
  - chấm bonus_val/bonus_test cho các model B1 và zero-shot;
  - chấm theo từng ảnh để tách kết quả theo ca và theo nguồn ảnh;
  - viết handoff làm slide `handoff_slides_2026-12-13.md`, kèm báo cáo tương tác `model_report_2026-12-13.html`.
- Kết quả (mIoU %):
  - REAL qua 3 seed: BDD test 62.24 ± 0.87, bonus_test 63.02 ± 1.16, gộp test 64.41 ± 1.01, ca tối 53.61 ± 1.49.
  - Seed 42 (63.11 / 64.32) là seed tốt nhất.
  - Ensemble 3 seed: BDD test 63.48, bonus_test 64.50.
  - NOSYN (bỏ 1046 ảnh tổng hợp): trên 822 ảnh thật của bonus_test đạt 65.52, trong khi các seed REAL đạt 63.2–65.3. Trên ảnh AI của bonus_val chỉ đạt 46.5, so với 52.4.
  - MSI (đặt nhãn biển báo của Mapillary thành ignore): precision lớp sign trên BDD tăng từ 74 lên 81, nhưng mIoU không đổi.
- Rút ra:
  - Train lại cùng công thức thì dao động khoảng ±1 mIoU, nên chênh lệch dưới khoảng 2 điểm giữa hai lần chạy đơn lẻ không đủ để kết luận.
  - Ảnh đêm thật giúp rõ, vượt nhiễu: ACDC ban đêm 52.3 ± 0.75, trong khi bản chưa có đêm thật được 45.9.
  - Ảnh tổng hợp chỉ giúp trên ảnh tổng hợp.
  - `best.pt` chọn theo minival bắt nhầm nhiễu: seed 2 và seed 3 lấy checkpoint ở iter 10k và 8k.
- Model chọn: `segformer_b2__gpu_12g__PHUBNREAL` (seed 42), vì có điểm chọn cao nhất: 58.91.
- Cần team quyết:
  - Đưa ảnh đêm thật vào bonus_val (hiện bonus_val có 68% ảnh AI, ca tối toàn ảnh AI).
  - Bỏ khỏi bonus_test 108 ảnh phu_dark/phu_night được vẽ lại từ ảnh BDD train.
  - Thống nhất quy ước nhãn biển báo giữa Mapillary và BDD.
  - Chia lại split để dùng được 818 ảnh đêm thật đang bị loại.
- Việc tiếp theo: xem mục 11 trong `handoff_slides_2026-12-13.md`.

## 2026-12-12
- Đã làm: 6 run SegFormer-B2 có thêm dữ liệu bonus của team (`data_bn_fn1/`).
  - Các run chạy tự động bằng `scripts/run_queue.py`, dùng notebook `train_gpu_local.ipynb` và hàng đợi `configs/queue/bonus_20261212.yaml`.
  - Mọi run dùng init Cityscapes, 20000 iter, và `best.pt` được chọn trên BDD minival.
  - Quy tắc chọn model: trung bình mIoU của minival và bonus_val. Không chọn trên test.
- Kết quả (mIoU %):

  | Run | Thay đổi | minival | test | test TTA | bonus_val | bonus_test | Điểm chọn |
  |---|---|---|---|---|---|---|---|
  | PHU | B2, chỉ BDD (12-06) | 56.92 | 63.27 | 64.10 | 55.24 | 58.06 | 56.08 |
  | PHUBN1 | thêm 1517 ảnh `data_bn_fn1/train`, loss `ce` | 55.92 | 61.99 | 63.20 | 60.64 | 61.64 | 58.28 |
  | PHUBN1OH | PHUBN1 với loss `ohem` | 56.02 | 62.35 | 63.38 | 61.35 | 61.78 | 58.69 |
  | PHUBNNOMAP | PHUBN1OH bỏ 372 ảnh mapillary | 55.61 | 63.31 | 64.09 | 60.70 | 59.85 | 58.16 |
  | **PHUBNREAL** | PHUBN1OH thêm 380 ảnh đêm thật | 56.04 | 63.11 | 64.03 | 61.78 | 64.32 | **58.91** |
  | PHUBNREALW | PHUBNREAL thêm trọng số lớp sqrt | 55.68 | 62.69 | 63.68 | 61.64 | 64.13 | 58.66 |

  - bonus_test theo ca (mỗi ca 332 ảnh), từ PHU sang PHUBNREAL:
    - sáng 61.5 → 66.7;
    - chiều 63.9 → 70.3;
    - tối 48.6 → 55.1 (ACDC 46.6 → 53.1, NightCity 45.2 → 48.0).
  - Ensemble PHU + PHUBNREAL (`results/ensemble__b2_phu_real/`, trọng số bằng nhau): test 63.88, bonus_test 62.86. Không dùng, vì bonus_test thấp hơn PHUBNREAL đơn và thời gian suy luận gấp đôi.
  - Ảnh so sánh PHU và PHUBNREAL ban đêm ở `results/compare_night/`:
    - Tập ảnh là 182 ảnh đêm thật ACDC và NightCity trong bonus_test; 127 ảnh tốt lên.
    - Có 6 ảnh tăng nhiều nhất và 2 ảnh giảm nhiều nhất.
- Rút ra:
  - 380 ảnh đêm thật có ích hơn 994 ảnh đêm tổng hợp. Ảnh tổng hợp chỉ giúp ca tối tăng khoảng 1 điểm và làm giảm điểm trên ACDC và NightCity.
  - Mapillary gán nhãn `traffic sign` dày hơn BDD.
    - Bỏ ảnh mapillary thì `traffic sign` trên BDD tăng 2.6 (precision 75 → 81.5).
    - Đổi lại mất phần lợi cho person, rider, wall.
    - Sign trên các ảnh mapillary của bonus_test giảm 43.0 → 27.9.
  - Trọng số lớp sqrt tăng recall của các lớp yếu 5–12 điểm nhưng giảm precision, nên IoU không đổi. Bỏ hướng này (giống PHUW trên B1).
  - `ohem` so với `ce`: +0.4 trên test, nằm trong mức nhiễu.
- Vướng mắc / cần team quyết:
  - bonus_val (217 ảnh) không có ảnh đêm thật.
  - GT của m33 được làm từ dự đoán của PHU nên thiên vị PHU.
  - Mỗi cấu hình mới chạy một seed.
- Model chọn: `segformer_b2__gpu_12g__PHUBNREAL`.
- Đang chạy: `PHUBNREALMSI`, tức PHUBNREAL với các pixel `traffic sign` của 372 mask mapillary đặt thành ignore (`scripts/mapillary_sign_ignore.py`).
- Việc tiếp theo:
  - thêm ảnh đêm thật, hoặc chia lại split bonus;
  - đưa ảnh đêm thật vào bonus_val;
  - chạy lại PHUBNREAL với seed khác;
  - cân nhắc B3.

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

## 2026-12-07
- Đã làm (chỉ suy luận, không train): cải thiện các lớp mảnh `wall`, `fence`, `pole`, `traffic light`, `traffic sign` của `segformer_b2__gpu_12g__PHU`.
  - `src/evaluate.py` thêm multi-scale TTA (`--scales`), mặc định giữ hành vi cũ, có test `test_predict_scales`. Chi tiết trong nhật ký sai lệch của `pipeline.md`.
  - Eval B2 trên minival: chỉ flip, và flip kèm 3 bộ scale.
  - Ensemble B2@512 + PHUHR@720 (`results/ensemble__b2_hr/`).
  - Thử thêm ensemble với B2 flip + (1.0, 1.5) trên minival bằng script ngoài repo, không lưu kết quả.
- Kết quả minival (500 ảnh, dùng để chọn). ms/ảnh đo theo cách của `scripts/benchmark.py` (batch 1, 50 lần):

  | Cấu hình | mIoU | mIoU bỏ `train` | wall | fence | pole | traffic light | traffic sign | ms/ảnh |
  |---|---|---|---|---|---|---|---|---|
  | B2 không TTA | 0.5692 | 0.6008 | 0.474 | 0.551 | 0.340 | 0.246 | 0.498 | 47.6 |
  | B2 flip | 0.5681 | 0.5996 | 0.470 | 0.553 | 0.370 | 0.256 | 0.512 | 87.7 |
  | B2 flip + scale 0.75/1/1.25/1.5 | 0.5681 | 0.5996 | 0.471 | 0.556 | 0.361 | 0.254 | 0.520 | 474.2 |
  | B2 flip + scale 1/1.25/1.5 | 0.5697 | 0.6013 | 0.469 | 0.554 | 0.370 | 0.260 | 0.526 | 416.8 |
  | B2 flip + scale 1/1.5 | 0.5711 | 0.6028 | 0.467 | 0.554 | **0.377** | **0.261** | **0.529** | 279.2 |
  | Ensemble B2 + PHUHR, trọng số đều 0.5/0.5 | 0.5754 | 0.6073 | 0.442 | 0.538 | 0.375 | 0.253 | 0.507 | 85.7 |
  | **Ensemble B2 + PHUHR, tuned 0.6/0.4** | **0.5812** | **0.6134** | 0.471 | 0.549 | 0.372 | 0.254 | 0.513 | 85.7 |
  | Ensemble 0.6/0.4, B2 dùng flip + scale 1/1.5 | 0.5799 | 0.6121 | 0.452 | 0.545 | 0.385 | 0.259 | 0.522 | ~315 (ước tính) |

  - **Chọn `ensemble__b2_hr` (tuned 0.6/0.4):** minival +0.0120 so với B2 (+0.0126 khi bỏ `train`). Tốc độ 85.7 ms, ngang B2 flip (87.7 ms).
  - Test (chỉ báo cáo): mIoU 0.6423, bỏ `train` 0.6780. B2 là 0.6327, B2 flip là 0.6410. So với B2 trên test: `pole` +0.047, `traffic light` +0.021, `traffic sign` +0.017, `fence` +0.007, `wall` −0.007. Leave-one-out: chỉ còn B2 là 0.6327, chỉ còn PHUHR là 0.6081.
  - Multi-scale tăng lớp mảnh nhỏ (`pole` +0.037, `traffic sign` +0.031 so với không TTA). Đổi lại `wall` giảm và tổng chỉ tăng +0.0019, chậm gấp 5.9 lần. Bỏ scale nhỏ (0.75) thì tốt hơn. Không chọn.
  - Ghép multi-scale vào ensemble không tăng thêm (0.5799 < 0.5812). Chỉ flip trên minival còn giảm −0.0011, nhưng trên test lại +0.0083, nên chênh lệch nằm trong nhiễu.
  - Tune trọng số ở 720×1280 cho ra cùng trọng số 0.6/0.4 như ở 360×640, nên độ phân giải lúc tune không ảnh hưởng với 2 model.
  - Bộ scale 1/1.5/2.0 bị dừng: batch 4 ở 1024×1820 làm đầy 12 GB VRAM và chạy 56 phút chưa xong (bộ 1/1.5 chỉ mất 129 s).
- Nhận xét: suy luận chỉ giúp được `pole`, `traffic light`, `traffic sign` (+0.01–0.05). `wall` và `fence` gần như không đổi: lỗi nhầm với `building` là lỗi ngữ nghĩa, không phải do độ phân giải.
- Việc tiếp theo (gợi ý, chưa chạy):
  - Train B2 ở 720 với crop 720×1280 (`hw.base_short=720 hw.crop_size=[720,1280] hw.batch_size=2 hw.accum=4`). Cần smoke test khoảng 100 iter để đo VRAM và s/iter; ước tính khoảng 9 h.
  - Thêm loss `ce_lovasz` (CE + Lovász-softmax) để tối ưu trực tiếp IoU. Một run B2 512 khoảng 4.5 h.
  - B3: chờ team quyết theo README §0.3.
  - Đề xuất Hương QC tính nhất quán nhãn `wall`/`fence`/`building`.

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
