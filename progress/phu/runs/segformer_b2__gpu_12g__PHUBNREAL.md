# segformer_b2__gpu_12g__PHUBNREAL

Sinh bởi `scripts/report_run.py` ngày 2026-12-12. Split cho bảng per-class / ma trận: `test`. Baseline: `segformer_b1__zeroshot`. Run trước: `segformer_b2__gpu_12g__PHUBN1OH`.

## 1. Định danh

| Mục | Giá trị |
|---|---|
| Run | `segformer_b2__gpu_12g__PHUBNREAL` |
| Owner | PHUBNREAL |
| Ngày train xong | 2026-12-12 |
| Commit code | `11d0e6e-dirty` |
| GPU | NVIDIA GeForce RTX 3060 |
| Python | 3.12.10 (Windows) |
| torch | 2.14.1+cu130 cuda 13.0 cudnn 92400 |
| transformers | 5.24.1 |

## 2. Cấu hình

| Key | Giá trị |
|---|---|
| `run_name` | `segformer_b2__gpu_12g__PHUBNREAL` |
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
| `train.sec_per_iter` | `0.7617` |

## 3. Thay đổi so với run trước

| Key | segformer_b2__gpu_12g__PHUBN1OH | segformer_b2__gpu_12g__PHUBNREAL |
|---|---|---|
| `model.class_weight_power` | `—` | `0` |
| `train.sec_per_iter` | `0.7686` | `0.7617` |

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
| minival | 0.5604 | 0.6974 | 0.9092 | 0.6516 | 0.7405 | 0.6857 | +0.1505 | +0.0002 | +0.0116 |
| test | 0.6311 | 0.7743 | 0.9373 | 0.7262 | 0.7668 | 0.7450 | +0.1634 | +0.0076 | +0.0032 |
| test_tta | 0.6403 | 0.7855 | 0.9396 | 0.7315 | 0.7759 | 0.7520 | +0.1727 | +0.0065 | +0.0016 |

## 6. Per-class (test)

Thiểu số: P1/P2 theo README §0.4. % pixel = tỉ lệ pixel GT của class trên split này (bỏ 255).

| Class | Thiểu số | % pixel | IoU | Precision | Recall | F1 | AP | IoU run trước | Δ IoU | Δ AP | IoU baseline | Δ IoU vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| road |  | 25.02 | 0.9539 | 0.9789 | 0.9739 | 0.9764 | 0.9902 | 0.9510 | +0.0029 | +0.0007 | 0.9030 | +0.0509 |
| sidewalk |  | 2.37 | 0.6866 | 0.8334 | 0.7959 | 0.8142 | 0.8418 | 0.6743 | +0.0123 | +0.0010 | 0.4973 | +0.1894 |
| building |  | 17.25 | 0.8683 | 0.9214 | 0.9377 | 0.9295 | 0.9742 | 0.8643 | +0.0040 | +0.0005 | 0.7649 | +0.1034 |
| wall | P2 | 0.41 | 0.3797 | 0.5639 | 0.5376 | 0.5504 | 0.5521 | 0.4620 | -0.0823 | -0.0656 | 0.1262 | +0.2535 |
| fence |  | 0.93 | 0.5091 | 0.6806 | 0.6690 | 0.6747 | 0.7116 | 0.5080 | +0.0011 | -0.0211 | 0.2810 | +0.2281 |
| pole |  | 1.12 | 0.4882 | 0.7274 | 0.5976 | 0.6561 | 0.7027 | 0.4766 | +0.0116 | +0.0110 | 0.3604 | +0.1279 |
| traffic light | P2 | 0.16 | 0.5637 | 0.7431 | 0.7002 | 0.7210 | 0.7546 | 0.5441 | +0.0196 | +0.0060 | 0.3770 | +0.1867 |
| traffic sign | P2 | 0.27 | 0.5338 | 0.7436 | 0.6542 | 0.6961 | 0.7111 | 0.5262 | +0.0077 | +0.0100 | 0.3600 | +0.1739 |
| vegetation |  | 17.87 | 0.8697 | 0.9197 | 0.9412 | 0.9303 | 0.9736 | 0.8698 | -0.0001 | -0.0009 | 0.8184 | +0.0513 |
| terrain |  | 1.06 | 0.5050 | 0.6879 | 0.6551 | 0.6711 | 0.6992 | 0.5067 | -0.0017 | +0.0011 | 0.3784 | +0.1266 |
| sky |  | 20.75 | 0.9568 | 0.9804 | 0.9754 | 0.9779 | 0.9948 | 0.9562 | +0.0005 | +0.0005 | 0.9047 | +0.0520 |
| person | P2 | 0.32 | 0.6534 | 0.8676 | 0.7258 | 0.7904 | 0.8184 | 0.6527 | +0.0007 | +0.0037 | 0.5621 | +0.0913 |
| rider | P1 | 0.01 | 0.5579 | 0.7451 | 0.6896 | 0.7162 | 0.7464 | 0.5263 | +0.0316 | +0.0053 | 0.3582 | +0.1997 |
| car |  | 10.51 | 0.9007 | 0.9364 | 0.9594 | 0.9478 | 0.9792 | 0.8955 | +0.0052 | +0.0032 | 0.8342 | +0.0666 |
| truck |  | 1.18 | 0.5509 | 0.7894 | 0.6458 | 0.7104 | 0.7288 | 0.5179 | +0.0330 | +0.0378 | 0.2368 | +0.3140 |
| bus |  | 0.73 | 0.8350 | 0.9297 | 0.8913 | 0.9101 | 0.9637 | 0.7881 | +0.0469 | +0.0338 | 0.2681 | +0.5669 |
| train | P1 | 0.01 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0002 | 0.0000 | +0.0000 | +0.0000 | 0.0000 | +0.0000 |
| motorcycle | P1 | 0.03 | 0.5689 | 0.7670 | 0.6877 | 0.7252 | 0.7652 | 0.5372 | +0.0316 | +0.0232 | 0.4601 | +0.1087 |
| bicycle | P1 | 0.02 | 0.6087 | 0.7533 | 0.7602 | 0.7568 | 0.8042 | 0.5888 | +0.0199 | +0.0107 | 0.3948 | +0.2139 |

Trung bình trên 8 class thiểu số:

| Run | mean IoU | mean AP |
|---|---|---|
| segformer_b1__zeroshot | 0.3298 | 0.4880 |
| segformer_b2__gpu_12g__PHUBN1OH | 0.4797 | 0.6448 |
| segformer_b2__gpu_12g__PHUBNREAL | 0.4833 | 0.6440 |

## 7. Top 10 cặp nhầm (test)

% = phần pixel GT của class bị dự đoán thành class kia.

| GT | Dự đoán | % pixel GT | % run trước |
|---|---|---|---|
| train | car | 70.93 | 70.84 |
| truck | car | 25.15 | 29.44 |
| wall | fence | 20.00 | 9.66 |
| person | building | 18.73 | 17.85 |
| pole | building | 18.43 | 18.61 |
| terrain | vegetation | 18.12 | 19.90 |
| motorcycle | car | 17.47 | 17.95 |
| traffic sign | building | 16.53 | 17.74 |
| wall | building | 15.36 | 14.12 |
| traffic light | building | 15.09 | 16.44 |

## 8. Lịch sử train (mỗi lần eval minival)

| iter | loss | lr | sec/iter | minival mIoU |  |
|---|---|---|---|---|---|
| 2000 | 1.17821 | 5.838e-05 | 0.764 | 0.52975 |  |
| 4000 | 1.16215 | 5.190e-05 | 0.7633 | 0.54 |  |
| 6000 | 1.16518 | 4.541e-05 | 0.7648 | 0.53761 |  |
| 8000 | 1.12081 | 3.892e-05 | 0.7644 | 0.54882 |  |
| 10000 | 1.06826 | 3.244e-05 | 0.7643 | 0.55501 |  |
| 12000 | 1.00564 | 2.595e-05 | 0.7664 | 0.55034 |  |
| 14000 | 1.03144 | 1.946e-05 | 0.7633 | 0.55404 |  |
| 16000 | 1.00027 | 1.298e-05 | 0.764 | 0.55263 |  |
| 18000 | 0.96476 | 6.490e-06 | 0.7651 | 0.56017 |  |
| 20000 | 0.98286 | 3.243e-09 | 0.7644 | 0.5604 | best |

## 9. Benchmark

`scripts/benchmark.py`: NVIDIA GeForce RTX 3060, bf16, batch 1, input 512×910 → output 720×1280, 100 lần đo.

| Mục | Không TTA | TTA (flip) |
|---|---|---|
| Latency mean (ms) | 45.46 | 84.28 |
| Latency p50 / p90 (ms) | 44.8 / 47.87 | 83.7 / 86.55 |
| FPS | 22.0 | 11.87 |
| Peak GPU memory (GB) | 1.06 | 1.07 |

| Mục | Giá trị |
|---|---|
| Tham số (M) | 27.36 |
| best.pt (MB) | 104.5 |
| Tổng iter | 20000 |
| sec/iter (đo đầu run) | 0.7617 |
| Giờ train (từ train_log) | 4.26 |

## 10. Hình

**Ma trận dự đoán, chuẩn hoá theo hàng (recall %)**

![Ma trận dự đoán, chuẩn hoá theo hàng (recall %)](../../../results/segformer_b2__gpu_12g__PHUBNREAL/vis/cm_test_recall.png)

**Ma trận dự đoán, chuẩn hoá theo cột (precision %)**

![Ma trận dự đoán, chuẩn hoá theo cột (precision %)](../../../results/segformer_b2__gpu_12g__PHUBNREAL/vis/cm_test_precision.png)

**Chênh lệch ma trận recall so với `segformer_b2__gpu_12g__PHUBN1OH` (xanh = tăng)**

![Chênh lệch ma trận recall so với `segformer_b2__gpu_12g__PHUBN1OH` (xanh = tăng)](../../../results/segformer_b2__gpu_12g__PHUBNREAL/vis/cm_test_diff_vs_prev.png)

**Đường precision–recall từng class (nét liền = run này, nét đứt = run trước)**

![Đường precision–recall từng class (nét liền = run này, nét đứt = run trước)](../../../results/segformer_b2__gpu_12g__PHUBNREAL/vis/pr_curves_test.png)

**Đường train**

![Đường train](../../../results/segformer_b2__gpu_12g__PHUBNREAL/vis/train_curve.png)

**Per-class IoU (test)**

![Per-class IoU (test)](../../../results/segformer_b2__gpu_12g__PHUBNREAL/vis/per_class_iou.png)

<!-- MANUAL: phần dưới dòng này viết tay, script giữ nguyên khi chạy lại -->
## 11. Nhận xét

- ...
