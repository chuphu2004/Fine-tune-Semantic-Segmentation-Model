# segformer_b2__gpu_12g__PHUBNREALNOSYN

Sinh bởi `scripts/report_run.py` ngày 2026-12-13. Split cho bảng per-class / ma trận: `test`. Baseline: `segformer_b1__zeroshot`. Run trước: `segformer_b2__gpu_12g__PHUBNREAL`.

## 1. Định danh

| Mục | Giá trị |
|---|---|
| Run | `segformer_b2__gpu_12g__PHUBNREALNOSYN` |
| Owner | PHUBNREALNOSYN |
| Ngày train xong | 2026-12-13 |
| Commit code | `5e3a647-dirty` |
| GPU | NVIDIA GeForce RTX 3060 |
| Python | 3.12.10 (Windows) |
| torch | 2.14.1+cu130 cuda 13.0 cudnn 92400 |
| transformers | 5.24.1 |

## 2. Cấu hình

| Key | Giá trị |
|---|---|
| `run_name` | `segformer_b2__gpu_12g__PHUBNREALNOSYN` |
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
| `model.loss` | `ohem` |
| `model.class_weight_power` | `0` |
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
| `train.sec_per_iter` | `0.7611` |

## 3. Thay đổi so với run trước

| Key | segformer_b2__gpu_12g__PHUBNREAL | segformer_b2__gpu_12g__PHUBNREALNOSYN |
|---|---|---|
| `train.sec_per_iter` | `0.7617` | `0.7611` |

## 4. Dữ liệu

| Mục | Giá trị |
|---|---|
| Phiên bản dữ liệu (README §0.6) | `data_bn_fn1-synth+realnight380` |
| Ảnh train | 6500 |
| Ảnh minival / test | 500 / 1000 |
| Lô dữ liệu thêm | không (chưa có lô Release) |

## 5. Tổng hợp chỉ số

mAP: AP theo pixel từ xác suất softmax (one-vs-rest, bỏ pixel 255), trung bình 19 class (`src/metrics.py`).

| Split | mIoU | mAP | Pixel acc | mAcc (mean recall) | Mean precision | Mean F1 | Δ mIoU vs baseline | Δ mIoU vs run trước | Δ mAP vs run trước |
|---|---|---|---|---|---|---|---|---|---|
| minival | 0.5652 | 0.6913 | 0.9111 | 0.6629 | 0.7330 | 0.6887 | +0.1553 | +0.0048 | -0.0062 |
| test | 0.6354 | 0.7771 | 0.9383 | 0.7355 | 0.7650 | 0.7490 | +0.1677 | +0.0043 | +0.0028 |
| test_tta | 0.6421 | 0.7879 | 0.9406 | 0.7404 | 0.7706 | 0.7540 | +0.1744 | +0.0017 | +0.0024 |

## 6. Per-class (test)

Thiểu số: P1/P2 theo README §0.4. % pixel = tỉ lệ pixel GT của class trên split này (bỏ 255).

| Class | Thiểu số | % pixel | IoU | Precision | Recall | F1 | AP | IoU run trước | Δ IoU | Δ AP | IoU baseline | Δ IoU vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| road |  | 25.02 | 0.9540 | 0.9783 | 0.9746 | 0.9765 | 0.9911 | 0.9539 | +0.0001 | +0.0009 | 0.9030 | +0.0510 |
| sidewalk |  | 2.37 | 0.6861 | 0.8365 | 0.7924 | 0.8138 | 0.8436 | 0.6866 | -0.0005 | +0.0017 | 0.4973 | +0.1888 |
| building |  | 17.25 | 0.8681 | 0.9204 | 0.9386 | 0.9294 | 0.9755 | 0.8683 | -0.0002 | +0.0012 | 0.7649 | +0.1032 |
| wall | P2 | 0.41 | 0.4401 | 0.6135 | 0.6088 | 0.6112 | 0.5828 | 0.3797 | +0.0603 | +0.0307 | 0.1262 | +0.3138 |
| fence |  | 0.93 | 0.5341 | 0.7109 | 0.6824 | 0.6963 | 0.7453 | 0.5091 | +0.0250 | +0.0336 | 0.2810 | +0.2531 |
| pole |  | 1.12 | 0.4885 | 0.7090 | 0.6111 | 0.6564 | 0.6977 | 0.4882 | +0.0003 | -0.0050 | 0.3604 | +0.1282 |
| traffic light | P2 | 0.16 | 0.5659 | 0.7400 | 0.7063 | 0.7228 | 0.7640 | 0.5637 | +0.0022 | +0.0094 | 0.3770 | +0.1888 |
| traffic sign | P2 | 0.27 | 0.5264 | 0.7314 | 0.6525 | 0.6897 | 0.7036 | 0.5338 | -0.0075 | -0.0075 | 0.3600 | +0.1664 |
| vegetation |  | 17.87 | 0.8709 | 0.9222 | 0.9399 | 0.9310 | 0.9728 | 0.8697 | +0.0011 | -0.0008 | 0.8184 | +0.0525 |
| terrain |  | 1.06 | 0.5178 | 0.7016 | 0.6640 | 0.6823 | 0.7059 | 0.5050 | +0.0128 | +0.0067 | 0.3784 | +0.1394 |
| sky |  | 20.75 | 0.9570 | 0.9805 | 0.9755 | 0.9780 | 0.9948 | 0.9568 | +0.0002 | +0.0000 | 0.9047 | +0.0522 |
| person | P2 | 0.32 | 0.6517 | 0.8553 | 0.7324 | 0.7891 | 0.8192 | 0.6534 | -0.0018 | +0.0008 | 0.5621 | +0.0896 |
| rider | P1 | 0.01 | 0.5400 | 0.6807 | 0.7231 | 0.7013 | 0.7632 | 0.5579 | -0.0179 | +0.0168 | 0.3582 | +0.1818 |
| car |  | 10.51 | 0.9015 | 0.9372 | 0.9595 | 0.9482 | 0.9787 | 0.9007 | +0.0008 | -0.0006 | 0.8342 | +0.0674 |
| truck |  | 1.18 | 0.5685 | 0.8151 | 0.6527 | 0.7249 | 0.7229 | 0.5509 | +0.0176 | -0.0058 | 0.2368 | +0.3317 |
| bus |  | 0.73 | 0.8537 | 0.9378 | 0.9050 | 0.9211 | 0.9716 | 0.8350 | +0.0187 | +0.0078 | 0.2681 | +0.5856 |
| train | P1 | 0.01 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0002 | 0.0000 | +0.0000 | +0.0000 | 0.0000 | +0.0000 |
| motorcycle | P1 | 0.03 | 0.5647 | 0.7498 | 0.6959 | 0.7218 | 0.7667 | 0.5689 | -0.0041 | +0.0016 | 0.4601 | +0.1046 |
| bicycle | P1 | 0.02 | 0.5836 | 0.7154 | 0.7601 | 0.7370 | 0.7652 | 0.6087 | -0.0251 | -0.0390 | 0.3948 | +0.1888 |

Trung bình trên 8 class thiểu số:

| Run | mean IoU | mean AP |
|---|---|---|
| segformer_b1__zeroshot | 0.3298 | 0.4880 |
| segformer_b2__gpu_12g__PHUBNREAL | 0.4833 | 0.6440 |
| segformer_b2__gpu_12g__PHUBNREALNOSYN | 0.4840 | 0.6456 |

## 7. Top 10 cặp nhầm (test)

% = phần pixel GT của class bị dự đoán thành class kia.

| GT | Dự đoán | % pixel GT | % run trước |
|---|---|---|---|
| train | car | 70.74 | 70.93 |
| truck | car | 24.96 | 25.15 |
| wall | building | 21.15 | 15.36 |
| person | building | 18.51 | 18.73 |
| pole | building | 17.67 | 18.43 |
| traffic sign | building | 16.64 | 16.53 |
| terrain | vegetation | 16.05 | 18.12 |
| motorcycle | car | 15.68 | 17.47 |
| traffic light | building | 14.72 | 15.09 |
| sidewalk | road | 11.87 | 11.83 |

## 8. Lịch sử train (mỗi lần eval minival)

| iter | loss | lr | sec/iter | minival mIoU |  |
|---|---|---|---|---|---|
| 2000 | 1.18132 | 5.838e-05 | 0.7624 | 0.53971 |  |
| 4000 | 1.13695 | 5.190e-05 | 0.7634 | 0.54192 |  |
| 6000 | 1.04895 | 4.541e-05 | 0.7683 | 0.5434 |  |
| 8000 | 1.08139 | 3.892e-05 | 0.7637 | 0.53766 |  |
| 10000 | 1.02519 | 3.244e-05 | 0.7636 | 0.55863 |  |
| 12000 | 1.01771 | 2.595e-05 | 0.7647 | 0.56127 |  |
| 14000 | 1.0028 | 1.946e-05 | 0.7635 | 0.55446 |  |
| 16000 | 0.99226 | 1.298e-05 | 0.7691 | 0.56049 |  |
| 18000 | 0.92823 | 6.490e-06 | 0.7639 | 0.56519 | best |
| 20000 | 0.97235 | 3.243e-09 | 0.7648 | 0.55749 |  |

## 9. Benchmark

`scripts/benchmark.py`: NVIDIA GeForce RTX 3060, bf16, batch 1, input 512×910 → output 720×1280, 100 lần đo.

| Mục | Không TTA | TTA (flip) |
|---|---|---|
| Latency mean (ms) | 44.44 | 83.72 |
| Latency p50 / p90 (ms) | 44.04 / 45.99 | 83.36 / 85.72 |
| FPS | 22.5 | 11.94 |
| Peak GPU memory (GB) | 1.06 | 1.07 |

| Mục | Giá trị |
|---|---|
| Tham số (M) | 27.36 |
| best.pt (MB) | 104.5 |
| Tổng iter | 20000 |
| sec/iter (đo đầu run) | 0.7611 |
| Giờ train (từ train_log) | 4.25 |

## 10. Hình

**Ma trận dự đoán, chuẩn hoá theo hàng (recall %)**

![Ma trận dự đoán, chuẩn hoá theo hàng (recall %)](../../../results/segformer_b2__gpu_12g__PHUBNREALNOSYN/vis/cm_test_recall.png)

**Ma trận dự đoán, chuẩn hoá theo cột (precision %)**

![Ma trận dự đoán, chuẩn hoá theo cột (precision %)](../../../results/segformer_b2__gpu_12g__PHUBNREALNOSYN/vis/cm_test_precision.png)

**Chênh lệch ma trận recall so với `segformer_b2__gpu_12g__PHUBNREAL` (xanh = tăng)**

![Chênh lệch ma trận recall so với `segformer_b2__gpu_12g__PHUBNREAL` (xanh = tăng)](../../../results/segformer_b2__gpu_12g__PHUBNREALNOSYN/vis/cm_test_diff_vs_prev.png)

**Đường precision–recall từng class (nét liền = run này, nét đứt = run trước)**

![Đường precision–recall từng class (nét liền = run này, nét đứt = run trước)](../../../results/segformer_b2__gpu_12g__PHUBNREALNOSYN/vis/pr_curves_test.png)

**Đường train**

![Đường train](../../../results/segformer_b2__gpu_12g__PHUBNREALNOSYN/vis/train_curve.png)

**Per-class IoU (test)**

![Per-class IoU (test)](../../../results/segformer_b2__gpu_12g__PHUBNREALNOSYN/vis/per_class_iou.png)

<!-- MANUAL: phần dưới dòng này viết tay, script giữ nguyên khi chạy lại -->
## 11. Nhận xét

- ...
