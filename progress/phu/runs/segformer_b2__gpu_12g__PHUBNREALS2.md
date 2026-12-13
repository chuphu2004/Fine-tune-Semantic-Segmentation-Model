# segformer_b2__gpu_12g__PHUBNREALS2

Sinh bởi `scripts/report_run.py` ngày 2026-12-13. Split cho bảng per-class / ma trận: `test`. Baseline: `segformer_b1__zeroshot`. Run trước: `segformer_b2__gpu_12g__PHUBNREAL`.

## 1. Định danh

| Mục | Giá trị |
|---|---|
| Run | `segformer_b2__gpu_12g__PHUBNREALS2` |
| Owner | PHUBNREALS2 |
| Ngày train xong | 2026-12-13 |
| Commit code | `5e3a647-dirty` |
| GPU | NVIDIA GeForce RTX 3060 |
| Python | 3.12.10 (Windows) |
| torch | 2.14.1+cu130 cuda 13.0 cudnn 92400 |
| transformers | 5.24.1 |

## 2. Cấu hình

| Key | Giá trị |
|---|---|
| `run_name` | `segformer_b2__gpu_12g__PHUBNREALS2` |
| `model_key` | `segformer_b2` |
| `seed` | `2` |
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
| `train.sec_per_iter` | `0.7857` |

## 3. Thay đổi so với run trước

| Key | segformer_b2__gpu_12g__PHUBNREAL | segformer_b2__gpu_12g__PHUBNREALS2 |
|---|---|---|
| `seed` | `42` | `2` |
| `train.sec_per_iter` | `0.7617` | `0.7857` |

## 4. Dữ liệu

| Mục | Giá trị |
|---|---|
| Phiên bản dữ liệu (README §0.6) | `data_bn_fn1+realnight380` |
| Ảnh train | 6500 |
| Ảnh minival / test | 500 / 1000 |
| Lô dữ liệu thêm | không (chưa có lô Release) |

## 5. Tổng hợp chỉ số

mAP: AP theo pixel từ xác suất softmax (one-vs-rest, bỏ pixel 255), trung bình 19 class (`src/metrics.py`).

| Split | mIoU | mAP | Pixel acc | mAcc (mean recall) | Mean precision | Mean F1 | Δ mIoU vs baseline | Δ mIoU vs run trước | Δ mAP vs run trước |
|---|---|---|---|---|---|---|---|---|---|
| minival | 0.5555 | 0.6908 | 0.9084 | 0.6404 | 0.7516 | 0.6802 | +0.1456 | -0.0049 | -0.0066 |
| test | 0.6223 | 0.7686 | 0.9359 | 0.7102 | 0.7748 | 0.7382 | +0.1547 | -0.0087 | -0.0058 |
| test_tta | 0.6299 | 0.7810 | 0.9383 | 0.7148 | 0.7829 | 0.7441 | +0.1622 | -0.0105 | -0.0045 |

## 6. Per-class (test)

Thiểu số: P1/P2 theo README §0.4. % pixel = tỉ lệ pixel GT của class trên split này (bỏ 255).

| Class | Thiểu số | % pixel | IoU | Precision | Recall | F1 | AP | IoU run trước | Δ IoU | Δ AP | IoU baseline | Δ IoU vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| road |  | 25.02 | 0.9515 | 0.9778 | 0.9725 | 0.9751 | 0.9903 | 0.9539 | -0.0025 | +0.0001 | 0.9030 | +0.0485 |
| sidewalk |  | 2.37 | 0.6671 | 0.7936 | 0.8072 | 0.8003 | 0.8313 | 0.6866 | -0.0195 | -0.0106 | 0.4973 | +0.1698 |
| building |  | 17.25 | 0.8656 | 0.9185 | 0.9376 | 0.9280 | 0.9711 | 0.8683 | -0.0027 | -0.0032 | 0.7649 | +0.1007 |
| wall | P2 | 0.41 | 0.4303 | 0.6075 | 0.5960 | 0.6017 | 0.5824 | 0.3797 | +0.0506 | +0.0303 | 0.1262 | +0.3041 |
| fence |  | 0.93 | 0.5091 | 0.6748 | 0.6747 | 0.6747 | 0.7351 | 0.5091 | +0.0000 | +0.0235 | 0.2810 | +0.2281 |
| pole |  | 1.12 | 0.4751 | 0.7265 | 0.5786 | 0.6442 | 0.6860 | 0.4882 | -0.0131 | -0.0167 | 0.3604 | +0.1148 |
| traffic light | P2 | 0.16 | 0.5527 | 0.7255 | 0.6989 | 0.7119 | 0.7573 | 0.5637 | -0.0110 | +0.0027 | 0.3770 | +0.1757 |
| traffic sign | P2 | 0.27 | 0.5230 | 0.7698 | 0.6199 | 0.6868 | 0.7079 | 0.5338 | -0.0109 | -0.0032 | 0.3600 | +0.1630 |
| vegetation |  | 17.87 | 0.8697 | 0.9199 | 0.9410 | 0.9303 | 0.9752 | 0.8697 | +0.0000 | +0.0016 | 0.8184 | +0.0513 |
| terrain |  | 1.06 | 0.4747 | 0.7374 | 0.5714 | 0.6438 | 0.7003 | 0.5050 | -0.0303 | +0.0012 | 0.3784 | +0.0964 |
| sky |  | 20.75 | 0.9562 | 0.9803 | 0.9749 | 0.9776 | 0.9951 | 0.9568 | -0.0006 | +0.0003 | 0.9047 | +0.0514 |
| person | P2 | 0.32 | 0.6436 | 0.8435 | 0.7309 | 0.7832 | 0.7909 | 0.6534 | -0.0098 | -0.0275 | 0.5621 | +0.0815 |
| rider | P1 | 0.01 | 0.5102 | 0.8336 | 0.5680 | 0.6756 | 0.6927 | 0.5579 | -0.0478 | -0.0536 | 0.3582 | +0.1519 |
| car |  | 10.51 | 0.8965 | 0.9299 | 0.9615 | 0.9454 | 0.9721 | 0.9007 | -0.0042 | -0.0071 | 0.8342 | +0.0624 |
| truck |  | 1.18 | 0.5169 | 0.8011 | 0.5931 | 0.6815 | 0.7110 | 0.5509 | -0.0339 | -0.0178 | 0.2368 | +0.2801 |
| bus |  | 0.73 | 0.8440 | 0.9253 | 0.9057 | 0.9154 | 0.9670 | 0.8350 | +0.0090 | +0.0033 | 0.2681 | +0.5759 |
| train | P1 | 0.01 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0003 | 0.0000 | +0.0000 | +0.0000 | 0.0000 | +0.0000 |
| motorcycle | P1 | 0.03 | 0.5565 | 0.8020 | 0.6452 | 0.7151 | 0.7541 | 0.5689 | -0.0124 | -0.0111 | 0.4601 | +0.0964 |
| bicycle | P1 | 0.02 | 0.5818 | 0.7544 | 0.7178 | 0.7356 | 0.7825 | 0.6087 | -0.0269 | -0.0217 | 0.3948 | +0.1870 |

Trung bình trên 8 class thiểu số:

| Run | mean IoU | mean AP |
|---|---|---|
| segformer_b1__zeroshot | 0.3298 | 0.4880 |
| segformer_b2__gpu_12g__PHUBNREAL | 0.4833 | 0.6440 |
| segformer_b2__gpu_12g__PHUBNREALS2 | 0.4748 | 0.6335 |

## 7. Top 10 cặp nhầm (test)

% = phần pixel GT của class bị dự đoán thành class kia.

| GT | Dự đoán | % pixel GT | % run trước |
|---|---|---|---|
| train | car | 70.95 | 70.93 |
| truck | car | 29.54 | 25.15 |
| motorcycle | car | 20.30 | 17.47 |
| terrain | vegetation | 20.11 | 18.12 |
| traffic sign | building | 19.13 | 16.53 |
| person | building | 18.80 | 18.73 |
| pole | building | 18.78 | 18.43 |
| wall | building | 16.60 | 15.36 |
| traffic light | building | 16.42 | 15.09 |
| terrain | sidewalk | 13.58 | 8.90 |

## 8. Lịch sử train (mỗi lần eval minival)

| iter | loss | lr | sec/iter | minival mIoU |  |
|---|---|---|---|---|---|
| 2000 | 1.20065 | 5.838e-05 | 0.8017 | 0.51888 |  |
| 4000 | 1.15554 | 5.190e-05 | 0.7792 | 0.53918 |  |
| 6000 | 1.17071 | 4.541e-05 | 0.7746 | 0.54463 |  |
| 8000 | 1.11686 | 3.892e-05 | 0.7837 | 0.55109 |  |
| 10000 | 1.05552 | 3.244e-05 | 0.7661 | 0.55554 | best |
| 12000 | 1.02134 | 2.595e-05 | 0.7659 | 0.55502 |  |
| 14000 | 1.01629 | 1.946e-05 | 0.7664 | 0.55109 |  |
| 16000 | 1.00505 | 1.298e-05 | 0.7638 | 0.55082 |  |
| 18000 | 0.96464 | 6.490e-06 | 0.7639 | 0.55235 |  |
| 20000 | 0.98153 | 3.243e-09 | 0.7645 | 0.55461 |  |

## 9. Benchmark

`scripts/benchmark.py`: NVIDIA GeForce RTX 3060, bf16, batch 1, input 512×910 → output 720×1280, 100 lần đo.

| Mục | Không TTA | TTA (flip) |
|---|---|---|
| Latency mean (ms) | 43.08 | 83.63 |
| Latency p50 / p90 (ms) | 42.94 / 43.92 | 82.96 / 86.21 |
| FPS | 23.21 | 11.96 |
| Peak GPU memory (GB) | 1.06 | 1.07 |

| Mục | Giá trị |
|---|---|
| Tham số (M) | 27.36 |
| best.pt (MB) | 104.5 |
| Tổng iter | 20000 |
| sec/iter (đo đầu run) | 0.7857 |
| Giờ train (từ train_log) | 4.48 |

## 10. Hình

**Ma trận dự đoán, chuẩn hoá theo hàng (recall %)**

![Ma trận dự đoán, chuẩn hoá theo hàng (recall %)](../../../results/segformer_b2__gpu_12g__PHUBNREALS2/vis/cm_test_recall.png)

**Ma trận dự đoán, chuẩn hoá theo cột (precision %)**

![Ma trận dự đoán, chuẩn hoá theo cột (precision %)](../../../results/segformer_b2__gpu_12g__PHUBNREALS2/vis/cm_test_precision.png)

**Chênh lệch ma trận recall so với `segformer_b2__gpu_12g__PHUBNREAL` (xanh = tăng)**

![Chênh lệch ma trận recall so với `segformer_b2__gpu_12g__PHUBNREAL` (xanh = tăng)](../../../results/segformer_b2__gpu_12g__PHUBNREALS2/vis/cm_test_diff_vs_prev.png)

**Đường precision–recall từng class (nét liền = run này, nét đứt = run trước)**

![Đường precision–recall từng class (nét liền = run này, nét đứt = run trước)](../../../results/segformer_b2__gpu_12g__PHUBNREALS2/vis/pr_curves_test.png)

**Đường train**

![Đường train](../../../results/segformer_b2__gpu_12g__PHUBNREALS2/vis/train_curve.png)

**Per-class IoU (test)**

![Per-class IoU (test)](../../../results/segformer_b2__gpu_12g__PHUBNREALS2/vis/per_class_iou.png)

<!-- MANUAL: phần dưới dòng này viết tay, script giữ nguyên khi chạy lại -->
## 11. Nhận xét

- ...
