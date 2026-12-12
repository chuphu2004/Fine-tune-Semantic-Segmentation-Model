# segformer_b2__gpu_12g__PHUBNNOMAP

Sinh bởi `scripts/report_run.py` ngày 2026-12-12. Split cho bảng per-class / ma trận: `test`. Baseline: `segformer_b1__zeroshot`. Run trước: `segformer_b2__gpu_12g__PHUBN1OH`.

## 1. Định danh

| Mục | Giá trị |
|---|---|
| Run | `segformer_b2__gpu_12g__PHUBNNOMAP` |
| Owner | PHUBNNOMAP |
| Ngày train xong | 2026-12-12 |
| Commit code | `11d0e6e-dirty` |
| GPU | NVIDIA GeForce RTX 3060 |
| Python | 3.12.10 (Windows) |
| torch | 2.14.1+cu130 cuda 13.0 cudnn 92400 |
| transformers | 5.24.1 |

## 2. Cấu hình

| Key | Giá trị |
|---|---|
| `run_name` | `segformer_b2__gpu_12g__PHUBNNOMAP` |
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
| `train.sec_per_iter` | `0.7618` |

## 3. Thay đổi so với run trước

| Key | segformer_b2__gpu_12g__PHUBN1OH | segformer_b2__gpu_12g__PHUBNNOMAP |
|---|---|---|
| `model.class_weight_power` | `—` | `0` |
| `train.sec_per_iter` | `0.7686` | `0.7618` |

## 4. Dữ liệu

| Mục | Giá trị |
|---|---|
| Phiên bản dữ liệu (README §0.6) | `data_bn_fn1-mapillary` |
| Ảnh train | 6500 |
| Ảnh minival / test | 500 / 1000 |
| Lô dữ liệu thêm | không (chưa có lô Release) |

## 5. Tổng hợp chỉ số

mAP: AP theo pixel từ xác suất softmax (one-vs-rest, bỏ pixel 255), trung bình 19 class (`src/metrics.py`).

| Split | mIoU | mAP | Pixel acc | mAcc (mean recall) | Mean precision | Mean F1 | Δ mIoU vs baseline | Δ mIoU vs run trước | Δ mAP vs run trước |
|---|---|---|---|---|---|---|---|---|---|
| minival | 0.5561 | 0.6852 | 0.9088 | 0.6491 | 0.7328 | 0.6817 | +0.1462 | -0.0041 | -0.0007 |
| test | 0.6331 | 0.7756 | 0.9367 | 0.7263 | 0.7737 | 0.7477 | +0.1654 | +0.0097 | +0.0045 |
| test_tta | 0.6409 | 0.7850 | 0.9390 | 0.7289 | 0.7829 | 0.7533 | +0.1732 | +0.0070 | +0.0010 |

## 6. Per-class (test)

Thiểu số: P1/P2 theo README §0.4. % pixel = tỉ lệ pixel GT của class trên split này (bỏ 255).

| Class | Thiểu số | % pixel | IoU | Precision | Recall | F1 | AP | IoU run trước | Δ IoU | Δ AP | IoU baseline | Δ IoU vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| road |  | 25.02 | 0.9506 | 0.9764 | 0.9730 | 0.9747 | 0.9892 | 0.9510 | -0.0004 | -0.0004 | 0.9030 | +0.0476 |
| sidewalk |  | 2.37 | 0.6752 | 0.8134 | 0.7989 | 0.8061 | 0.8355 | 0.6743 | +0.0009 | -0.0054 | 0.4973 | +0.1779 |
| building |  | 17.25 | 0.8642 | 0.9108 | 0.9440 | 0.9271 | 0.9742 | 0.8643 | -0.0001 | +0.0005 | 0.7649 | +0.0992 |
| wall | P2 | 0.41 | 0.4690 | 0.6890 | 0.5949 | 0.6385 | 0.6393 | 0.4620 | +0.0070 | +0.0216 | 0.1262 | +0.3427 |
| fence |  | 0.93 | 0.5410 | 0.7247 | 0.6810 | 0.7022 | 0.7541 | 0.5080 | +0.0330 | +0.0213 | 0.2810 | +0.2600 |
| pole |  | 1.12 | 0.4791 | 0.7239 | 0.5863 | 0.6479 | 0.6961 | 0.4766 | +0.0025 | +0.0044 | 0.3604 | +0.1188 |
| traffic light | P2 | 0.16 | 0.5431 | 0.7302 | 0.6795 | 0.7039 | 0.7302 | 0.5441 | -0.0009 | -0.0184 | 0.3770 | +0.1661 |
| traffic sign | P2 | 0.27 | 0.5525 | 0.8150 | 0.6318 | 0.7118 | 0.7406 | 0.5262 | +0.0264 | +0.0395 | 0.3600 | +0.1926 |
| vegetation |  | 17.87 | 0.8672 | 0.9267 | 0.9311 | 0.9289 | 0.9749 | 0.8698 | -0.0026 | +0.0004 | 0.8184 | +0.0489 |
| terrain |  | 1.06 | 0.5279 | 0.7036 | 0.6789 | 0.6910 | 0.7100 | 0.5067 | +0.0212 | +0.0119 | 0.3784 | +0.1495 |
| sky |  | 20.75 | 0.9549 | 0.9789 | 0.9750 | 0.9769 | 0.9947 | 0.9562 | -0.0014 | +0.0004 | 0.9047 | +0.0501 |
| person | P2 | 0.32 | 0.6512 | 0.8760 | 0.7173 | 0.7888 | 0.8119 | 0.6527 | -0.0015 | -0.0028 | 0.5621 | +0.0891 |
| rider | P1 | 0.01 | 0.5214 | 0.7052 | 0.6667 | 0.6854 | 0.7458 | 0.5263 | -0.0049 | +0.0047 | 0.3582 | +0.1632 |
| car |  | 10.51 | 0.9009 | 0.9392 | 0.9567 | 0.9479 | 0.9802 | 0.8955 | +0.0054 | +0.0042 | 0.8342 | +0.0668 |
| truck |  | 1.18 | 0.5557 | 0.7832 | 0.6567 | 0.7144 | 0.7070 | 0.5179 | +0.0378 | +0.0160 | 0.2368 | +0.3189 |
| bus |  | 0.73 | 0.8436 | 0.9235 | 0.9070 | 0.9152 | 0.9640 | 0.7881 | +0.0555 | +0.0341 | 0.2681 | +0.5755 |
| train | P1 | 0.01 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0002 | 0.0000 | +0.0000 | +0.0000 | 0.0000 | +0.0000 |
| motorcycle | P1 | 0.03 | 0.5532 | 0.7722 | 0.6611 | 0.7123 | 0.7179 | 0.5372 | +0.0159 | -0.0241 | 0.4601 | +0.0931 |
| bicycle | P1 | 0.02 | 0.5783 | 0.7082 | 0.7592 | 0.7328 | 0.7711 | 0.5888 | -0.0105 | -0.0224 | 0.3948 | +0.1835 |

Trung bình trên 8 class thiểu số:

| Run | mean IoU | mean AP |
|---|---|---|
| segformer_b1__zeroshot | 0.3298 | 0.4880 |
| segformer_b2__gpu_12g__PHUBN1OH | 0.4797 | 0.6448 |
| segformer_b2__gpu_12g__PHUBNNOMAP | 0.4836 | 0.6446 |

## 7. Top 10 cặp nhầm (test)

% = phần pixel GT của class bị dự đoán thành class kia.

| GT | Dự đoán | % pixel GT | % run trước |
|---|---|---|---|
| train | car | 70.65 | 70.84 |
| truck | car | 23.42 | 29.44 |
| pole | building | 20.00 | 18.61 |
| person | building | 19.65 | 17.85 |
| traffic sign | building | 19.50 | 17.74 |
| wall | building | 17.39 | 14.12 |
| traffic light | building | 16.87 | 16.44 |
| motorcycle | car | 16.45 | 17.95 |
| terrain | vegetation | 13.28 | 19.90 |
| sidewalk | road | 12.02 | 12.84 |

## 8. Lịch sử train (mỗi lần eval minival)

| iter | loss | lr | sec/iter | minival mIoU |  |
|---|---|---|---|---|---|
| 2000 | 1.18405 | 5.838e-05 | 0.7649 | 0.52672 |  |
| 4000 | 1.13151 | 5.190e-05 | 0.7643 | 0.53823 |  |
| 6000 | 1.10841 | 4.541e-05 | 0.765 | 0.54553 |  |
| 8000 | 1.09004 | 3.892e-05 | 0.7762 | 0.53525 |  |
| 10000 | 1.03519 | 3.244e-05 | 0.7657 | 0.54596 |  |
| 12000 | 1.02206 | 2.595e-05 | 0.7653 | 0.53722 |  |
| 14000 | 0.98095 | 1.946e-05 | 0.7642 | 0.55194 |  |
| 16000 | 1.01419 | 1.298e-05 | 0.769 | 0.55612 | best |
| 18000 | 0.99947 | 6.490e-06 | 0.7645 | 0.55461 |  |
| 20000 | 0.99391 | 3.243e-09 | 0.7648 | 0.55418 |  |

## 9. Benchmark

`scripts/benchmark.py`: NVIDIA GeForce RTX 3060, bf16, batch 1, input 512×910 → output 720×1280, 100 lần đo.

| Mục | Không TTA | TTA (flip) |
|---|---|---|
| Latency mean (ms) | 45.52 | 84.84 |
| Latency p50 / p90 (ms) | 45.1 / 47.72 | 84.21 / 87.33 |
| FPS | 21.97 | 11.79 |
| Peak GPU memory (GB) | 1.06 | 1.07 |

| Mục | Giá trị |
|---|---|
| Tham số (M) | 27.36 |
| best.pt (MB) | 104.5 |
| Tổng iter | 20000 |
| sec/iter (đo đầu run) | 0.7618 |
| Giờ train (từ train_log) | 4.3 |

## 10. Hình

**Ma trận dự đoán, chuẩn hoá theo hàng (recall %)**

![Ma trận dự đoán, chuẩn hoá theo hàng (recall %)](../../../results/segformer_b2__gpu_12g__PHUBNNOMAP/vis/cm_test_recall.png)

**Ma trận dự đoán, chuẩn hoá theo cột (precision %)**

![Ma trận dự đoán, chuẩn hoá theo cột (precision %)](../../../results/segformer_b2__gpu_12g__PHUBNNOMAP/vis/cm_test_precision.png)

**Chênh lệch ma trận recall so với `segformer_b2__gpu_12g__PHUBN1OH` (xanh = tăng)**

![Chênh lệch ma trận recall so với `segformer_b2__gpu_12g__PHUBN1OH` (xanh = tăng)](../../../results/segformer_b2__gpu_12g__PHUBNNOMAP/vis/cm_test_diff_vs_prev.png)

**Đường precision–recall từng class (nét liền = run này, nét đứt = run trước)**

![Đường precision–recall từng class (nét liền = run này, nét đứt = run trước)](../../../results/segformer_b2__gpu_12g__PHUBNNOMAP/vis/pr_curves_test.png)

**Đường train**

![Đường train](../../../results/segformer_b2__gpu_12g__PHUBNNOMAP/vis/train_curve.png)

**Per-class IoU (test)**

![Per-class IoU (test)](../../../results/segformer_b2__gpu_12g__PHUBNNOMAP/vis/per_class_iou.png)

<!-- MANUAL: phần dưới dòng này viết tay, script giữ nguyên khi chạy lại -->
## 11. Nhận xét

- ...
