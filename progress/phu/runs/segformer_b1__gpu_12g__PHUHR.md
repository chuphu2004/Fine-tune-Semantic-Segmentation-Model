# segformer_b1__gpu_12g__PHUHR

Sinh bởi `scripts/report_run.py` ngày 2026-12-06. Split cho bảng per-class / ma trận: `test`. Baseline: `segformer_b1__zeroshot`. Run trước: `segformer_b1__gpu_12g__PHU`.

## 1. Định danh

| Mục | Giá trị |
|---|---|
| Run | `segformer_b1__gpu_12g__PHUHR` |
| Owner | PHUHR |
| Ngày train xong | 2026-12-05 |
| Commit code | `09d6200-dirty` |
| GPU | NVIDIA GeForce RTX 3060 |
| Python | 3.12.10 (Windows) |
| torch | 2.14.1+cu130 cuda 13.0 cudnn 92400 |
| transformers | 5.24.1 |

## 2. Cấu hình

| Key | Giá trị |
|---|---|
| `run_name` | `segformer_b1__gpu_12g__PHUHR` |
| `model_key` | `segformer_b1` |
| `seed` | `42` |
| `model.arch` | `segformer` |
| `model.hf_id` | `nvidia/segformer-b1-finetuned-cityscapes-1024-1024` |
| `model.init` | `cityscapes` |
| `model.optimizer` | `adamw` |
| `model.lr` | `6e-05` |
| `model.weight_decay` | `0.01` |
| `model.backbone_lr_mult` | `1.0` |
| `model.head_lr_mult` | `10.0` |
| `model.loss` | `ce` |
| `model.ohem_thresh` | `0.7` |
| `model.ohem_min_kept` | `100000` |
| `model.grad_clip` | `None` |
| `model.warmup_iters` | `1500` |
| `model.mean` | `[0.485, 0.456, 0.406]` |
| `model.std` | `[0.229, 0.224, 0.225]` |
| `model.size_divisor` | `32` |
| `hw.name` | `gpu_12g` |
| `hw.precision` | `bf16` |
| `hw.base_short` | `720` |
| `hw.eval_short` | `None` |
| `hw.crop_size` | `[512, 1024]` |
| `hw.batch_size` | `4` |
| `hw.accum` | `2` |
| `hw.num_workers` | `4` |
| `hw.time_budget_hours` | `10` |
| `hw.max_iters` | `20000` |
| `hw.eval_interval` | `2000` |
| `hw.ckpt_root` | `checkpoints` |
| `train.total_iters` | `20000` |
| `train.sec_per_iter` | `0.3375` |

## 3. Thay đổi so với run trước

| Key | segformer_b1__gpu_12g__PHU | segformer_b1__gpu_12g__PHUHR |
|---|---|---|
| `hw.base_short` | `512` | `720` |
| `model.ohem_min_kept` | `—` | `100000` |
| `model.ohem_thresh` | `—` | `0.7` |
| `train.sec_per_iter` | `0.3612` | `0.3375` |

## 4. Dữ liệu

| Mục | Giá trị |
|---|---|
| Phiên bản dữ liệu (README §0.6) | `data_v0` |
| Ảnh train | 6500 |
| Ảnh minival / test | 500 / 1000 |
| Lô dữ liệu thêm | không (chưa có lô Release) |

## 5. Tổng hợp chỉ số

mAP: AP theo pixel từ xác suất softmax (one-vs-rest, bỏ pixel 255), trung bình 19 class (`src/metrics.py`).

| Split | mIoU | mAP | Pixel acc | mAcc (mean recall) | Mean precision | Mean F1 | Δ mIoU vs baseline | Δ mIoU vs run trước | Δ mAP vs run trước |
|---|---|---|---|---|---|---|---|---|---|
| minival | 0.5460 | 0.6923 | 0.9052 | 0.6458 | 0.7262 | 0.6731 | +0.1361 | -0.0037 | +0.0011 |
| test | 0.6082 | 0.7717 | 0.9324 | 0.7084 | 0.7525 | 0.7270 | +0.1405 | +0.0016 | +0.0133 |
| test_tta | 0.6118 | 0.7769 | 0.9330 | 0.7092 | 0.7564 | 0.7295 | +0.1441 | -0.0041 | +0.0049 |

## 6. Per-class (test)

Thiểu số: P1/P2 theo README §0.4. % pixel = tỉ lệ pixel GT của class trên split này (bỏ 255).

| Class | Thiểu số | % pixel | IoU | Precision | Recall | F1 | AP | IoU run trước | Δ IoU | Δ AP | IoU baseline | Δ IoU vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| road |  | 25.02 | 0.9382 | 0.9560 | 0.9806 | 0.9681 | 0.9928 | 0.9485 | -0.0102 | +0.0015 | 0.9030 | +0.0352 |
| sidewalk |  | 2.37 | 0.6167 | 0.8282 | 0.7071 | 0.7629 | 0.8353 | 0.6563 | -0.0396 | -0.0114 | 0.4973 | +0.1194 |
| building |  | 17.25 | 0.8631 | 0.9189 | 0.9343 | 0.9265 | 0.9766 | 0.8561 | +0.0070 | +0.0014 | 0.7649 | +0.0982 |
| wall | P2 | 0.41 | 0.3813 | 0.5844 | 0.5231 | 0.5521 | 0.5704 | 0.3347 | +0.0466 | +0.0702 | 0.1262 | +0.2551 |
| fence |  | 0.93 | 0.5041 | 0.6917 | 0.6503 | 0.6703 | 0.7189 | 0.4750 | +0.0292 | +0.0621 | 0.2810 | +0.2231 |
| pole |  | 1.12 | 0.5191 | 0.7693 | 0.6148 | 0.6834 | 0.7508 | 0.4444 | +0.0747 | +0.0800 | 0.3604 | +0.1587 |
| traffic light | P2 | 0.16 | 0.5474 | 0.8006 | 0.6338 | 0.7075 | 0.7711 | 0.5046 | +0.0428 | +0.0493 | 0.3770 | +0.1704 |
| traffic sign | P2 | 0.27 | 0.5445 | 0.8141 | 0.6217 | 0.7050 | 0.7402 | 0.4940 | +0.0504 | +0.0417 | 0.3600 | +0.1845 |
| vegetation |  | 17.87 | 0.8698 | 0.9249 | 0.9359 | 0.9304 | 0.9784 | 0.8622 | +0.0076 | +0.0010 | 0.8184 | +0.0514 |
| terrain |  | 1.06 | 0.4917 | 0.6847 | 0.6357 | 0.6593 | 0.7008 | 0.5032 | -0.0115 | -0.0284 | 0.3784 | +0.1134 |
| sky |  | 20.75 | 0.9545 | 0.9803 | 0.9731 | 0.9767 | 0.9949 | 0.9531 | +0.0014 | -0.0005 | 0.9047 | +0.0498 |
| person | P2 | 0.32 | 0.6512 | 0.8322 | 0.7496 | 0.7887 | 0.8216 | 0.6235 | +0.0277 | +0.0185 | 0.5621 | +0.0891 |
| rider | P1 | 0.01 | 0.4469 | 0.6490 | 0.5893 | 0.6177 | 0.6752 | 0.4532 | -0.0063 | +0.0323 | 0.3582 | +0.0886 |
| car |  | 10.51 | 0.8853 | 0.9371 | 0.9412 | 0.9392 | 0.9795 | 0.8919 | -0.0066 | +0.0019 | 0.8342 | +0.0511 |
| truck |  | 1.18 | 0.5051 | 0.7226 | 0.6267 | 0.6712 | 0.7211 | 0.5371 | -0.0319 | -0.0113 | 0.2368 | +0.2683 |
| bus |  | 0.73 | 0.8019 | 0.8897 | 0.8904 | 0.8901 | 0.9505 | 0.8331 | -0.0312 | -0.0120 | 0.2681 | +0.5338 |
| train | P1 | 0.01 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0010 | 0.0000 | +0.0000 | +0.0006 | 0.0000 | +0.0000 |
| motorcycle | P1 | 0.03 | 0.5471 | 0.7500 | 0.6691 | 0.7072 | 0.7646 | 0.5986 | -0.0515 | -0.0138 | 0.4601 | +0.0870 |
| bicycle | P1 | 0.02 | 0.4878 | 0.5646 | 0.7820 | 0.6557 | 0.7196 | 0.5569 | -0.0691 | -0.0303 | 0.3948 | +0.0930 |

Trung bình trên 8 class thiểu số:

| Run | mean IoU | mean AP |
|---|---|---|
| segformer_b1__zeroshot | 0.3298 | 0.4880 |
| segformer_b1__gpu_12g__PHU | 0.4457 | 0.6119 |
| segformer_b1__gpu_12g__PHUHR | 0.4508 | 0.6330 |

## 7. Top 10 cặp nhầm (test)

% = phần pixel GT của class bị dự đoán thành class kia.

| GT | Dự đoán | % pixel GT | % run trước |
|---|---|---|---|
| train | car | 71.87 | 71.13 |
| truck | car | 23.10 | 24.28 |
| sidewalk | road | 22.68 | 13.63 |
| traffic sign | building | 20.87 | 23.24 |
| wall | building | 18.90 | 20.60 |
| traffic light | building | 18.72 | 19.17 |
| pole | building | 17.94 | 21.26 |
| motorcycle | car | 17.68 | 14.11 |
| person | building | 16.04 | 18.46 |
| terrain | vegetation | 16.00 | 17.42 |

## 8. Lịch sử train (mỗi lần eval minival)

| iter | loss | lr | sec/iter | minival mIoU |  |
|---|---|---|---|---|---|
| 2000 | 0.37699 | 5.838e-05 | 0.3397 | 0.52131 |  |
| 4000 | 0.44138 | 5.190e-05 | 0.339 | 0.52033 |  |
| 6000 | 0.37606 | 4.541e-05 | 0.3404 | 0.5352 |  |
| 8000 | 0.35749 | 3.892e-05 | 0.3394 | 0.51965 |  |
| 10000 | 0.32274 | 3.244e-05 | 0.3427 | 0.52155 |  |
| 12000 | 0.30772 | 2.595e-05 | 0.3307 | 0.54341 |  |
| 14000 | 0.30813 | 1.946e-05 | 0.3306 | 0.53099 |  |
| 16000 | 0.27299 | 1.298e-05 | 0.3306 | 0.54598 | best |
| 18000 | 0.26681 | 6.490e-06 | 0.3273 | 0.54179 |  |
| 20000 | 0.2552 | 3.243e-09 | 0.3308 | 0.54424 |  |

## 9. Benchmark

`scripts/benchmark.py`: NVIDIA GeForce RTX 3060, bf16, batch 1, input 720×1280 → output 720×1280, 100 lần đo.

| Mục | Không TTA | TTA (flip) |
|---|---|---|
| Latency mean (ms) | 35.45 | 69.04 |
| Latency p50 / p90 (ms) | 35.18 / 36.78 | 68.72 / 70.58 |
| FPS | 28.21 | 14.48 |
| Peak GPU memory (GB) | 0.7 | 0.72 |

| Mục | Giá trị |
|---|---|
| Tham số (M) | 13.68 |
| best.pt (MB) | 52.3 |
| Tổng iter | 20000 |
| sec/iter (đo đầu run) | 0.3375 |
| Giờ train (từ train_log) | 1.87 |

## 10. Hình

**Ma trận dự đoán, chuẩn hoá theo hàng (recall %)**

![Ma trận dự đoán, chuẩn hoá theo hàng (recall %)](../../../results/segformer_b1__gpu_12g__PHUHR/vis/cm_test_recall.png)

**Ma trận dự đoán, chuẩn hoá theo cột (precision %)**

![Ma trận dự đoán, chuẩn hoá theo cột (precision %)](../../../results/segformer_b1__gpu_12g__PHUHR/vis/cm_test_precision.png)

**Chênh lệch ma trận recall so với `segformer_b1__gpu_12g__PHU` (xanh = tăng)**

![Chênh lệch ma trận recall so với `segformer_b1__gpu_12g__PHU` (xanh = tăng)](../../../results/segformer_b1__gpu_12g__PHUHR/vis/cm_test_diff_vs_prev.png)

**Đường precision–recall từng class (nét liền = run này, nét đứt = run trước)**

![Đường precision–recall từng class (nét liền = run này, nét đứt = run trước)](../../../results/segformer_b1__gpu_12g__PHUHR/vis/pr_curves_test.png)

**Đường train**

![Đường train](../../../results/segformer_b1__gpu_12g__PHUHR/vis/train_curve.png)

**Per-class IoU (test)**

![Per-class IoU (test)](../../../results/segformer_b1__gpu_12g__PHUHR/vis/per_class_iou.png)

<!-- MANUAL: phần dưới dòng này viết tay, script giữ nguyên khi chạy lại -->
## 11. Nhận xét

- Chỉ đổi một thứ so với run 1 (`segformer_b1__gpu_12g__PHU`): `hw.base_short` 512 sang 720. Ảnh train resize cạnh ngắn về 720 rồi random scale 0.5–2.0, crop vẫn 512×1024; eval và benchmark cũng ở 720×1280 (`eval_short` = `None`). Lý do: thu 720×1280 về 512×910 làm mất chi tiết của vật mảnh (`pole`, `traffic light`, `traffic sign`).
- Hai khoá `model.ohem_thresh`, `model.ohem_min_kept` ở mục 3 chỉ là khoá mới thêm vào config; loss vẫn `ce`, không ảnh hưởng run này.
- minival mIoU 0.5460 (−0.0037), checkpoint tốt nhất ở iter 16000. Queue giữ `base_short` 512 (luật: chọn trên minival, lớn hơn hẳn mới thắng).
- Chênh minival gần như toàn bộ do `train`: IoU 0.136 xuống 0.008, tức −0.0067 mIoU. Trên minival `train` chỉ có 16 923 px GT (0.005% pixel) nên rất nhiễu. Bỏ `train` ra: 0.5758 so với 0.5727 (+0.0031 cho 720).
- Test (chỉ để báo cáo): mIoU 0.6082 (+0.0016), mAP 0.7717 (+0.0133), mAcc 0.7084 (+0.0110). Riêng TTA thấp hơn: 0.6118 so với 0.6159; flip chỉ thêm +0.0036 (run 1: +0.0093).
- Lớp mảnh tăng rõ (test IoU): `pole` +0.0747, `traffic sign` +0.0504, `wall` +0.0466, `traffic light` +0.0428, `fence` +0.0292, `person` +0.0277. Precision và recall cùng tăng, ví dụ `pole` P 0.713 lên 0.769, R 0.541 lên 0.615. Lỗi "vật mảnh thành `building`" giảm (`pole` 21.26% xuống 17.94%, `traffic sign` 23.24% xuống 20.87%), `wall`→`fence` 21.76% xuống 15.46%.
- Lớp lớn và xe giảm: `bicycle` −0.0691, `motorcycle` −0.0515, `sidewalk` −0.0396, `truck` −0.0319, `bus` −0.0312, `terrain` −0.0115, `rider` −0.0063. `sidewalk`→`road` tăng 13.63% lên 22.68%. `bicycle` bị đoán thừa: precision 0.734 xuống 0.565, 40% pixel đoán nhầm thành `bicycle` thật ra là `car`; `motorcycle`→`bicycle` 1.30% lên 5.69%.
- Nghi do crop giữ 512×1024: ở 720×1280 (scale 1.0) mỗi crop chỉ thấy khoảng 57% khung hình, ở 512 thấy cả ảnh. Vật lớn thiếu ngữ cảnh, còn vật mảnh được lợi từ độ phân giải.
- 8 class thiểu số: mean IoU 0.4457 lên 0.4508, mean AP 0.6119 lên 0.6330. `train` trên test vẫn IoU = 0 (71.87% pixel thành `car`).
- Chi phí: train gần như không đổi vì crop cố định (0.3375 s/iter, 1.87 h). Suy luận chậm hơn 1.7 lần: 35.45 ms / 28.2 FPS (TTA 69.04 ms / 14.5 FPS) so với 21.26 ms / 47.0 FPS; peak GPU 0.70 GB so với 0.40 GB.

### Kết luận và việc tiếp theo

- Theo luật minival: giữ `base_short` 512, run 1 vẫn là run tốt nhất ở thời điểm này. Run sau (`PHUOH`) dùng 512.
- 720 không hẳn tệ hơn: lợi cho lớp mảnh, hại cho lớp lớn, và minival không phân biệt được vì nhiễu của `train`.
- Nếu muốn tận dụng 720: tăng crop theo độ phân giải để giữ ngữ cảnh (tốn bộ nhớ hơn), hoặc ensemble model 512 với model 720.
