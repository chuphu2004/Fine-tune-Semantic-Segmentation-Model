# segformer_b1__gpu_12g__PHU

Sinh bởi `scripts/report_run.py` ngày 2026-12-05. Split cho bảng per-class / ma trận: `test`. Baseline: `segformer_b1__zeroshot`. Run trước: `—`.

## 1. Định danh

| Mục | Giá trị |
|---|---|
| Run | `segformer_b1__gpu_12g__PHU` |
| Owner | PHU |
| Ngày train xong | 2026-12-04 |
| Commit code | `abf4fd7` |
| GPU | NVIDIA GeForce RTX 3060 |
| Python | 3.12.10 (Windows) |
| torch | 2.14.1+cu130 cuda 13.0 cudnn 92400 |
| transformers | 5.24.1 |

## 2. Cấu hình

| Key | Giá trị |
|---|---|
| `run_name` | `segformer_b1__gpu_12g__PHU` |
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
| `model.grad_clip` | `None` |
| `model.warmup_iters` | `1500` |
| `model.mean` | `[0.485, 0.456, 0.406]` |
| `model.std` | `[0.229, 0.224, 0.225]` |
| `model.size_divisor` | `32` |
| `hw.name` | `gpu_12g` |
| `hw.precision` | `bf16` |
| `hw.base_short` | `512` |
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
| `train.sec_per_iter` | `0.3612` |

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
| minival | 0.5497 | 0.6912 | 0.9046 | 0.6355 | 0.7823 | 0.6812 | +0.1398 | N/A | N/A |
| test | 0.6066 | 0.7584 | 0.9323 | 0.6974 | 0.7576 | 0.7242 | +0.1390 | N/A | N/A |
| test_tta | 0.6159 | 0.7720 | 0.9350 | 0.7021 | 0.7688 | 0.7317 | +0.1482 | N/A | N/A |

## 6. Per-class (test)

Thiểu số: P1/P2 theo README §0.4. % pixel = tỉ lệ pixel GT của class trên split này (bỏ 255).

| Class | Thiểu số | % pixel | IoU | Precision | Recall | F1 | AP | IoU run trước | Δ IoU | Δ AP | IoU baseline | Δ IoU vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| road |  | 25.02 | 0.9485 | 0.9748 | 0.9723 | 0.9735 | 0.9913 | N/A | N/A | N/A | 0.9030 | +0.0454 |
| sidewalk |  | 2.37 | 0.6563 | 0.8174 | 0.7690 | 0.7925 | 0.8467 | N/A | N/A | N/A | 0.4973 | +0.1590 |
| building |  | 17.25 | 0.8561 | 0.9112 | 0.9340 | 0.9224 | 0.9752 | N/A | N/A | N/A | 0.7649 | +0.0911 |
| wall | P2 | 0.41 | 0.3347 | 0.5784 | 0.4427 | 0.5015 | 0.5002 | N/A | N/A | N/A | 0.1262 | +0.2085 |
| fence |  | 0.93 | 0.4750 | 0.6591 | 0.6296 | 0.6440 | 0.6568 | N/A | N/A | N/A | 0.2810 | +0.1939 |
| pole |  | 1.12 | 0.4444 | 0.7126 | 0.5415 | 0.6154 | 0.6708 | N/A | N/A | N/A | 0.3604 | +0.0841 |
| traffic light | P2 | 0.16 | 0.5046 | 0.7423 | 0.6118 | 0.6708 | 0.7219 | N/A | N/A | N/A | 0.3770 | +0.1276 |
| traffic sign | P2 | 0.27 | 0.4940 | 0.7942 | 0.5666 | 0.6613 | 0.6985 | N/A | N/A | N/A | 0.3600 | +0.1341 |
| vegetation |  | 17.87 | 0.8622 | 0.9152 | 0.9372 | 0.9260 | 0.9774 | N/A | N/A | N/A | 0.8184 | +0.0438 |
| terrain |  | 1.06 | 0.5032 | 0.6846 | 0.6550 | 0.6695 | 0.7293 | N/A | N/A | N/A | 0.3784 | +0.1248 |
| sky |  | 20.75 | 0.9531 | 0.9765 | 0.9755 | 0.9760 | 0.9954 | N/A | N/A | N/A | 0.9047 | +0.0484 |
| person | P2 | 0.32 | 0.6235 | 0.8386 | 0.7085 | 0.7681 | 0.8031 | N/A | N/A | N/A | 0.5621 | +0.0614 |
| rider | P1 | 0.01 | 0.4532 | 0.6467 | 0.6023 | 0.6237 | 0.6429 | N/A | N/A | N/A | 0.3582 | +0.0949 |
| car |  | 10.51 | 0.8919 | 0.9332 | 0.9527 | 0.9428 | 0.9776 | N/A | N/A | N/A | 0.8342 | +0.0577 |
| truck |  | 1.18 | 0.5371 | 0.7739 | 0.6371 | 0.6988 | 0.7324 | N/A | N/A | N/A | 0.2368 | +0.3003 |
| bus |  | 0.73 | 0.8331 | 0.9235 | 0.8948 | 0.9089 | 0.9625 | N/A | N/A | N/A | 0.2681 | +0.5650 |
| train | P1 | 0.01 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0004 | N/A | N/A | N/A | 0.0000 | +0.0000 |
| motorcycle | P1 | 0.03 | 0.5986 | 0.7779 | 0.7220 | 0.7489 | 0.7783 | N/A | N/A | N/A | 0.4601 | +0.1385 |
| bicycle | P1 | 0.02 | 0.5569 | 0.7338 | 0.6979 | 0.7154 | 0.7499 | N/A | N/A | N/A | 0.3948 | +0.1621 |

Trung bình trên 8 class thiểu số:

| Run | mean IoU | mean AP |
|---|---|---|
| segformer_b1__zeroshot | 0.3298 | 0.4880 |
| segformer_b1__gpu_12g__PHU | 0.4457 | 0.6119 |

## 7. Top 10 cặp nhầm (test)

% = phần pixel GT của class bị dự đoán thành class kia.

| GT | Dự đoán | % pixel GT | % run trước |
|---|---|---|---|
| train | car | 71.13 | N/A |
| truck | car | 24.28 | N/A |
| traffic sign | building | 23.24 | N/A |
| wall | fence | 21.76 | N/A |
| pole | building | 21.26 | N/A |
| wall | building | 20.60 | N/A |
| traffic light | building | 19.17 | N/A |
| person | building | 18.46 | N/A |
| terrain | vegetation | 17.42 | N/A |
| motorcycle | car | 14.11 | N/A |

## 8. Lịch sử train (mỗi lần eval minival)

| iter | loss | lr | sec/iter | minival mIoU |  |
|---|---|---|---|---|---|
| 2000 | 0.34261 | 5.838e-05 | 0.369 | 0.50335 |  |
| 4000 | 0.36091 | 5.190e-05 | 0.3572 | 0.52159 |  |
| 6000 | 0.31522 | 4.541e-05 | 0.3425 | 0.52505 |  |
| 8000 | 0.29586 | 3.892e-05 | 0.3635 | 0.51092 |  |
| 10000 | 0.27382 | 3.244e-05 | 0.3535 | 0.52782 |  |
| 12000 | 0.24845 | 2.595e-05 | 0.3668 | 0.53719 |  |
| 14000 | 0.24957 | 1.946e-05 | 0.3545 | 0.52974 |  |
| 16000 | 0.21982 | 1.298e-05 | 0.3612 | 0.54475 |  |
| 18000 | 0.22058 | 6.490e-06 | 0.3466 | 0.54839 |  |
| 20000 | 0.20692 | 3.243e-09 | 0.3484 | 0.54971 | best |

## 9. Benchmark

`scripts/benchmark.py`: NVIDIA GeForce RTX 3060, bf16, batch 1, input 512×910 → output 720×1280, 100 lần đo.

| Mục | Không TTA | TTA (flip) |
|---|---|---|
| Latency mean (ms) | 21.26 | 40.72 |
| Latency p50 / p90 (ms) | 20.47 / 22.23 | 38.57 / 49.08 |
| FPS | 47.03 | 24.56 |
| Peak GPU memory (GB) | 0.4 | 0.4 |

| Mục | Giá trị |
|---|---|
| Tham số (M) | 13.68 |
| best.pt (MB) | 52.3 |
| Tổng iter | 20000 |
| sec/iter (đo đầu run) | 0.3612 |
| Giờ train (từ train_log) | 2.0 |

## 10. Hình

**Ma trận dự đoán, chuẩn hoá theo hàng (recall %)**

![Ma trận dự đoán, chuẩn hoá theo hàng (recall %)](../../../results/segformer_b1__gpu_12g__PHU/vis/cm_test_recall.png)

**Ma trận dự đoán, chuẩn hoá theo cột (precision %)**

![Ma trận dự đoán, chuẩn hoá theo cột (precision %)](../../../results/segformer_b1__gpu_12g__PHU/vis/cm_test_precision.png)

**Đường precision–recall từng class (nét liền = run này, nét đứt = run trước)**

![Đường precision–recall từng class (nét liền = run này, nét đứt = run trước)](../../../results/segformer_b1__gpu_12g__PHU/vis/pr_curves_test.png)

**Đường train**

![Đường train](../../../results/segformer_b1__gpu_12g__PHU/vis/train_curve.png)

**Per-class IoU (test)**

![Per-class IoU (test)](../../../results/segformer_b1__gpu_12g__PHU/vis/per_class_iou.png)

<!-- MANUAL: phần dưới dòng này viết tay, script giữ nguyên khi chạy lại -->
## 11. Nhận xét

- Fine-tune 20000 iter (khoảng 24.6 epoch) đưa test mIoU từ 0.4677 lên 0.6066 (+0.1390) và mAP từ 0.6081 lên 0.7584.
- Tăng nhiều nhất ở xe lớn và vật mỏng: `bus` +0.5650, `truck` +0.3003, `wall` +0.2085. Baseline Cityscapes nhầm xe tải/xe buýt BDD100K sang `car` rất nhiều.
- `train` IoU = 0 trên test: 71.13% pixel `train` bị đoán thành `car`. Class này chỉ chiếm 0.01% pixel test, không học được với dữ liệu hiện có. Đây là ưu tiên P1 cho lô dữ liệu thêm của Thư.
- Vật nhỏ bị nuốt vào `building`: `traffic sign` 23.24%, `pole` 21.26%, `traffic light` 19.17%, `person` 18.46% pixel GT bị đoán thành `building`.
- Precision trung bình (0.7576) cao hơn recall trung bình (mAcc 0.6974): model thiên về class lớn, bỏ sót class nhỏ.
- minival mIoU vẫn tăng tới iter cuối (0.5484 ở 18000, 0.5497 ở 20000): train dài hơn có thể còn lợi.

### Việc tiếp theo

- Run 2: thử `ce_weighted` để kéo recall class thiểu số (xem `segformer_b1__gpu_12g__PHUW.md`).
