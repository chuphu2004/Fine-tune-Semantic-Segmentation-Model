# segformer_b2__gpu_12g__PHUBN1

Sinh bởi `scripts/report_run.py` ngày 2026-12-11. Split cho bảng per-class / ma trận: `test`. Baseline: `segformer_b1__zeroshot`. Run trước: `segformer_b2__gpu_12g__PHU`.

## 1. Định danh

| Mục | Giá trị |
|---|---|
| Run | `segformer_b2__gpu_12g__PHUBN1` |
| Owner | PHUBN1 |
| Ngày train xong | 2026-12-11 |
| Commit code | `11d0e6e-dirty` |
| GPU | NVIDIA GeForce RTX 3060 |
| Python | 3.12.10 (Windows) |
| torch | 2.14.1+cu130 cuda 13.0 cudnn 92400 |
| transformers | 5.24.1 |

## 2. Cấu hình

| Key | Giá trị |
|---|---|
| `run_name` | `segformer_b2__gpu_12g__PHUBN1` |
| `model_key` | `segformer_b2` |
| `seed` | `42` |
| `model.arch` | `segformer` |
| `model.hf_id` | `nvidia/segformer-b2-finetuned-cityscapes-1024-1024` |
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
| `train.sec_per_iter` | `0.7418` |

## 3. Thay đổi so với run trước

| Key | segformer_b2__gpu_12g__PHU | segformer_b2__gpu_12g__PHUBN1 |
|---|---|---|
| `model.loss` | `ohem` | `ce` |
| `train.sec_per_iter` | `0.8002` | `0.7418` |

## 4. Dữ liệu

| Mục | Giá trị |
|---|---|
| Phiên bản dữ liệu (README §0.6) | `data_bn_fn1` |
| Ảnh train | 6500 |
| Ảnh minival / test | 500 / 1000 |
| Lô dữ liệu thêm | không (chưa có lô Release) |

## 5. Tổng hợp chỉ số

mAP: AP theo pixel từ xác suất softmax (one-vs-rest, bỏ pixel 255), trung bình 19 class (`src/metrics.py`).

| Split | mIoU | mAP | Pixel acc | mAcc (mean recall) | Mean precision | Mean F1 | Δ mIoU vs baseline | Δ mIoU vs run trước | Δ mAP vs run trước |
|---|---|---|---|---|---|---|---|---|---|
| minival | 0.5592 | 0.7042 | 0.9098 | 0.6506 | 0.7413 | 0.6841 | +0.1493 | -0.0100 | +0.0132 |
| test | 0.6199 | 0.7788 | 0.9350 | 0.7184 | 0.7591 | 0.7371 | +0.1523 | -0.0128 | -0.0011 |
| test_tta | 0.6320 | 0.7895 | 0.9379 | 0.7245 | 0.7730 | 0.7468 | +0.1643 | -0.0090 | +0.0023 |

## 6. Per-class (test)

Thiểu số: P1/P2 theo README §0.4. % pixel = tỉ lệ pixel GT của class trên split này (bỏ 255).

| Class | Thiểu số | % pixel | IoU | Precision | Recall | F1 | AP | IoU run trước | Δ IoU | Δ AP | IoU baseline | Δ IoU vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| road |  | 25.02 | 0.9484 | 0.9736 | 0.9734 | 0.9735 | 0.9918 | 0.9532 | -0.0048 | -0.0002 | 0.9030 | +0.0454 |
| sidewalk |  | 2.37 | 0.6745 | 0.8319 | 0.7810 | 0.8056 | 0.8547 | 0.6791 | -0.0046 | +0.0184 | 0.4973 | +0.1772 |
| building |  | 17.25 | 0.8633 | 0.9203 | 0.9330 | 0.9266 | 0.9768 | 0.8678 | -0.0046 | +0.0029 | 0.7649 | +0.0983 |
| wall | P2 | 0.41 | 0.4481 | 0.6165 | 0.6212 | 0.6189 | 0.6319 | 0.4444 | +0.0037 | -0.0002 | 0.1262 | +0.3218 |
| fence |  | 0.93 | 0.5088 | 0.6701 | 0.6788 | 0.6744 | 0.7228 | 0.5379 | -0.0291 | -0.0328 | 0.2810 | +0.2277 |
| pole |  | 1.12 | 0.4757 | 0.7113 | 0.5895 | 0.6447 | 0.7060 | 0.4894 | -0.0137 | +0.0018 | 0.3604 | +0.1153 |
| traffic light | P2 | 0.16 | 0.5363 | 0.7280 | 0.6706 | 0.6981 | 0.7517 | 0.5583 | -0.0221 | -0.0069 | 0.3770 | +0.1592 |
| traffic sign | P2 | 0.27 | 0.4998 | 0.7266 | 0.6155 | 0.6665 | 0.7042 | 0.5580 | -0.0582 | -0.0358 | 0.3600 | +0.1398 |
| vegetation |  | 17.87 | 0.8678 | 0.9174 | 0.9414 | 0.9292 | 0.9794 | 0.8693 | -0.0015 | +0.0042 | 0.8184 | +0.0494 |
| terrain |  | 1.06 | 0.5066 | 0.7035 | 0.6442 | 0.6725 | 0.7182 | 0.5130 | -0.0063 | +0.0213 | 0.3784 | +0.1283 |
| sky |  | 20.75 | 0.9544 | 0.9806 | 0.9728 | 0.9767 | 0.9955 | 0.9553 | -0.0008 | +0.0002 | 0.9047 | +0.0497 |
| person | P2 | 0.32 | 0.6436 | 0.8528 | 0.7241 | 0.7832 | 0.8223 | 0.6532 | -0.0096 | +0.0090 | 0.5621 | +0.0815 |
| rider | P1 | 0.01 | 0.4882 | 0.6682 | 0.6443 | 0.6561 | 0.7093 | 0.5105 | -0.0223 | -0.0235 | 0.3582 | +0.1299 |
| car |  | 10.51 | 0.8959 | 0.9342 | 0.9563 | 0.9451 | 0.9820 | 0.9031 | -0.0072 | +0.0051 | 0.8342 | +0.0618 |
| truck |  | 1.18 | 0.5503 | 0.7961 | 0.6406 | 0.7099 | 0.7527 | 0.5695 | -0.0192 | +0.0187 | 0.2368 | +0.3134 |
| bus |  | 0.73 | 0.7906 | 0.8999 | 0.8668 | 0.8831 | 0.9511 | 0.8289 | -0.0383 | -0.0122 | 0.2681 | +0.5225 |
| train | P1 | 0.01 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0002 | 0.0000 | +0.0000 | +0.0000 | 0.0000 | +0.0000 |
| motorcycle | P1 | 0.03 | 0.5383 | 0.7491 | 0.6568 | 0.6999 | 0.7458 | 0.5667 | -0.0284 | -0.0345 | 0.4601 | +0.0782 |
| bicycle | P1 | 0.02 | 0.5881 | 0.7424 | 0.7390 | 0.7407 | 0.8015 | 0.5635 | +0.0247 | +0.0435 | 0.3948 | +0.1934 |

Trung bình trên 8 class thiểu số:

| Run | mean IoU | mean AP |
|---|---|---|
| segformer_b1__zeroshot | 0.3298 | 0.4880 |
| segformer_b2__gpu_12g__PHU | 0.4818 | 0.6519 |
| segformer_b2__gpu_12g__PHUBN1 | 0.4678 | 0.6459 |

## 7. Top 10 cặp nhầm (test)

% = phần pixel GT của class bị dự đoán thành class kia.

| GT | Dự đoán | % pixel GT | % run trước |
|---|---|---|---|
| train | car | 71.09 | 70.85 |
| truck | car | 25.47 | 21.10 |
| traffic sign | building | 18.54 | 17.16 |
| pole | building | 18.25 | 17.72 |
| person | building | 18.02 | 18.36 |
| terrain | vegetation | 17.96 | 16.20 |
| wall | building | 16.45 | 17.18 |
| traffic light | building | 16.27 | 15.06 |
| motorcycle | car | 15.26 | 17.91 |
| sidewalk | road | 12.46 | 12.51 |

## 8. Lịch sử train (mỗi lần eval minival)

| iter | loss | lr | sec/iter | minival mIoU |  |
|---|---|---|---|---|---|
| 2000 | 0.34314 | 5.838e-05 | 0.7758 | 0.52986 |  |
| 4000 | 0.36434 | 5.190e-05 | 0.7595 | 0.53397 |  |
| 6000 | 0.25147 | 4.541e-05 | 0.7386 | 0.55238 |  |
| 8000 | 0.31732 | 3.892e-05 | 0.7408 | 0.55202 |  |
| 10000 | 0.238 | 3.244e-05 | 0.7405 | 0.55922 | best |
| 12000 | 0.23811 | 2.595e-05 | 0.7508 | 0.55234 |  |
| 14000 | 0.22875 | 1.946e-05 | 0.7407 | 0.55451 |  |
| 16000 | 0.2351 | 1.298e-05 | 0.7404 | 0.55581 |  |
| 18000 | 0.20834 | 6.490e-06 | 0.7415 | 0.55794 |  |
| 20000 | 0.20961 | 3.243e-09 | 0.7408 | 0.55718 |  |

## 9. Benchmark

`scripts/benchmark.py`: NVIDIA GeForce RTX 3060, bf16, batch 1, input 512×910 → output 720×1280, 100 lần đo.

| Mục | Không TTA | TTA (flip) |
|---|---|---|
| Latency mean (ms) | 49.48 | 89.74 |
| Latency p50 / p90 (ms) | 46.03 / 67.53 | 86.34 / 100.06 |
| FPS | 20.21 | 11.14 |
| Peak GPU memory (GB) | 1.06 | 1.07 |

| Mục | Giá trị |
|---|---|
| Tham số (M) | 27.36 |
| best.pt (MB) | 104.5 |
| Tổng iter | 20000 |
| sec/iter (đo đầu run) | 0.7418 |
| Giờ train (từ train_log) | 4.14 |

## 10. Hình

**Ma trận dự đoán, chuẩn hoá theo hàng (recall %)**

![Ma trận dự đoán, chuẩn hoá theo hàng (recall %)](../../../results/segformer_b2__gpu_12g__PHUBN1/vis/cm_test_recall.png)

**Ma trận dự đoán, chuẩn hoá theo cột (precision %)**

![Ma trận dự đoán, chuẩn hoá theo cột (precision %)](../../../results/segformer_b2__gpu_12g__PHUBN1/vis/cm_test_precision.png)

**Chênh lệch ma trận recall so với `segformer_b2__gpu_12g__PHU` (xanh = tăng)**

![Chênh lệch ma trận recall so với `segformer_b2__gpu_12g__PHU` (xanh = tăng)](../../../results/segformer_b2__gpu_12g__PHUBN1/vis/cm_test_diff_vs_prev.png)

**Đường precision–recall từng class (nét liền = run này, nét đứt = run trước)**

![Đường precision–recall từng class (nét liền = run này, nét đứt = run trước)](../../../results/segformer_b2__gpu_12g__PHUBN1/vis/pr_curves_test.png)

**Đường train**

![Đường train](../../../results/segformer_b2__gpu_12g__PHUBN1/vis/train_curve.png)

**Per-class IoU (test)**

![Per-class IoU (test)](../../../results/segformer_b2__gpu_12g__PHUBN1/vis/per_class_iou.png)

<!-- MANUAL: phần dưới dòng này viết tay, script giữ nguyên khi chạy lại -->
## 11. Nhận xét

- ...
