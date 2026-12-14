# segformer_b2__gpu_12g__PHUBNREALS3

Sinh bởi `scripts/report_run.py` ngày 2026-12-13. Split cho bảng per-class / ma trận: `test`. Baseline: `segformer_b1__zeroshot`. Run trước: `segformer_b2__gpu_12g__PHUBNREAL`.

## 1. Định danh

| Mục | Giá trị |
|---|---|
| Run | `segformer_b2__gpu_12g__PHUBNREALS3` |
| Owner | PHUBNREALS3 |
| Ngày train xong | 2026-12-13 |
| Commit code | `5e3a647-dirty` |
| GPU | NVIDIA GeForce RTX 3060 |
| Python | 3.12.10 (Windows) |
| torch | 2.14.1+cu130 cuda 13.0 cudnn 92400 |
| transformers | 5.24.1 |

## 2. Cấu hình

| Key | Giá trị |
|---|---|
| `run_name` | `segformer_b2__gpu_12g__PHUBNREALS3` |
| `model_key` | `segformer_b2` |
| `seed` | `3` |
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
| `train.sec_per_iter` | `0.7615` |

## 3. Thay đổi so với run trước

| Key | segformer_b2__gpu_12g__PHUBNREAL | segformer_b2__gpu_12g__PHUBNREALS3 |
|---|---|---|
| `seed` | `42` | `3` |
| `train.sec_per_iter` | `0.7617` | `0.7615` |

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
| minival | 0.5626 | 0.6886 | 0.9063 | 0.6591 | 0.7376 | 0.6874 | +0.1527 | +0.0022 | -0.0088 |
| test | 0.6137 | 0.7610 | 0.9331 | 0.7230 | 0.7443 | 0.7311 | +0.1461 | -0.0174 | -0.0133 |
| test_tta | 0.6224 | 0.7685 | 0.9358 | 0.7269 | 0.7535 | 0.7377 | +0.1547 | -0.0179 | -0.0170 |

## 6. Per-class (test)

Thiểu số: P1/P2 theo README §0.4. % pixel = tỉ lệ pixel GT của class trên split này (bỏ 255).

| Class | Thiểu số | % pixel | IoU | Precision | Recall | F1 | AP | IoU run trước | Δ IoU | Δ AP | IoU baseline | Δ IoU vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| road |  | 25.02 | 0.9507 | 0.9760 | 0.9735 | 0.9748 | 0.9910 | 0.9539 | -0.0032 | +0.0008 | 0.9030 | +0.0477 |
| sidewalk |  | 2.37 | 0.6667 | 0.8124 | 0.7880 | 0.8000 | 0.8368 | 0.6866 | -0.0199 | -0.0051 | 0.4973 | +0.1694 |
| building |  | 17.25 | 0.8603 | 0.9177 | 0.9322 | 0.9249 | 0.9710 | 0.8683 | -0.0080 | -0.0032 | 0.7649 | +0.0954 |
| wall | P2 | 0.41 | 0.3919 | 0.4909 | 0.6604 | 0.5631 | 0.5134 | 0.3797 | +0.0122 | -0.0387 | 0.1262 | +0.2657 |
| fence |  | 0.93 | 0.4880 | 0.6733 | 0.6394 | 0.6559 | 0.7143 | 0.5091 | -0.0211 | +0.0026 | 0.2810 | +0.2069 |
| pole |  | 1.12 | 0.4688 | 0.6937 | 0.5912 | 0.6384 | 0.6825 | 0.4882 | -0.0194 | -0.0202 | 0.3604 | +0.1085 |
| traffic light | P2 | 0.16 | 0.5519 | 0.7293 | 0.6940 | 0.7112 | 0.7570 | 0.5637 | -0.0118 | +0.0024 | 0.3770 | +0.1748 |
| traffic sign | P2 | 0.27 | 0.4715 | 0.6094 | 0.6757 | 0.6408 | 0.6678 | 0.5338 | -0.0623 | -0.0433 | 0.3600 | +0.1115 |
| vegetation |  | 17.87 | 0.8664 | 0.9247 | 0.9322 | 0.9284 | 0.9741 | 0.8697 | -0.0033 | +0.0005 | 0.8184 | +0.0480 |
| terrain |  | 1.06 | 0.5045 | 0.6620 | 0.6794 | 0.6706 | 0.6741 | 0.5050 | -0.0005 | -0.0250 | 0.3784 | +0.1261 |
| sky |  | 20.75 | 0.9550 | 0.9807 | 0.9733 | 0.9770 | 0.9945 | 0.9568 | -0.0018 | -0.0003 | 0.9047 | +0.0503 |
| person | P2 | 0.32 | 0.6450 | 0.8453 | 0.7313 | 0.7842 | 0.8128 | 0.6534 | -0.0085 | -0.0056 | 0.5621 | +0.0829 |
| rider | P1 | 0.01 | 0.5043 | 0.6717 | 0.6693 | 0.6705 | 0.6750 | 0.5579 | -0.0536 | -0.0714 | 0.3582 | +0.1461 |
| car |  | 10.51 | 0.8932 | 0.9324 | 0.9550 | 0.9436 | 0.9740 | 0.9007 | -0.0076 | -0.0052 | 0.8342 | +0.0590 |
| truck |  | 1.18 | 0.4869 | 0.7312 | 0.5931 | 0.6549 | 0.7037 | 0.5509 | -0.0640 | -0.0251 | 0.2368 | +0.2501 |
| bus |  | 0.73 | 0.7978 | 0.9391 | 0.8413 | 0.8875 | 0.9502 | 0.8350 | -0.0372 | -0.0135 | 0.2681 | +0.5296 |
| train | P1 | 0.01 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0003 | 0.0000 | +0.0000 | +0.0001 | 0.0000 | +0.0000 |
| motorcycle | P1 | 0.03 | 0.5463 | 0.8164 | 0.6228 | 0.7066 | 0.7626 | 0.5689 | -0.0226 | -0.0026 | 0.4601 | +0.0862 |
| bicycle | P1 | 0.02 | 0.6116 | 0.7348 | 0.7850 | 0.7590 | 0.8044 | 0.6087 | +0.0029 | +0.0002 | 0.3948 | +0.2168 |

Trung bình trên 8 class thiểu số:

| Run | mean IoU | mean AP |
|---|---|---|
| segformer_b1__zeroshot | 0.3298 | 0.4880 |
| segformer_b2__gpu_12g__PHUBNREAL | 0.4833 | 0.6440 |
| segformer_b2__gpu_12g__PHUBNREALS3 | 0.4653 | 0.6241 |

## 7. Top 10 cặp nhầm (test)

% = phần pixel GT của class bị dự đoán thành class kia.

| GT | Dự đoán | % pixel GT | % run trước |
|---|---|---|---|
| train | car | 70.55 | 70.93 |
| truck | car | 31.46 | 25.15 |
| person | building | 17.93 | 18.73 |
| pole | building | 17.61 | 18.43 |
| motorcycle | car | 16.26 | 17.47 |
| traffic light | building | 14.82 | 15.09 |
| traffic sign | building | 14.55 | 16.53 |
| wall | building | 14.47 | 15.36 |
| terrain | vegetation | 12.96 | 18.12 |
| sidewalk | road | 12.38 | 11.83 |

## 8. Lịch sử train (mỗi lần eval minival)

| iter | loss | lr | sec/iter | minival mIoU |  |
|---|---|---|---|---|---|
| 2000 | 1.20786 | 5.838e-05 | 0.7649 | 0.54203 |  |
| 4000 | 1.13422 | 5.190e-05 | 0.7653 | 0.54238 |  |
| 6000 | 1.148 | 4.541e-05 | 0.7635 | 0.55284 |  |
| 8000 | 1.03211 | 3.892e-05 | 0.7642 | 0.5626 | best |
| 10000 | 1.0525 | 3.244e-05 | 0.7653 | 0.55124 |  |
| 12000 | 1.05471 | 2.595e-05 | 0.7639 | 0.5534 |  |
| 14000 | 1.00415 | 1.946e-05 | 0.7642 | 0.55834 |  |
| 16000 | 0.95166 | 1.298e-05 | 0.7773 | 0.55479 |  |
| 18000 | 0.99364 | 6.490e-06 | 0.8033 | 0.55625 |  |
| 20000 | 0.98207 | 3.243e-09 | 0.8046 | 0.55753 |  |

## 9. Benchmark

`scripts/benchmark.py`: NVIDIA GeForce RTX 3060, bf16, batch 1, input 512×910 → output 720×1280, 100 lần đo.

| Mục | Không TTA | TTA (flip) |
|---|---|---|
| Latency mean (ms) | 49.13 | 91.02 |
| Latency p50 / p90 (ms) | 48.97 / 50.37 | 90.65 / 92.98 |
| FPS | 20.35 | 10.99 |
| Peak GPU memory (GB) | 1.06 | 1.07 |

| Mục | Giá trị |
|---|---|
| Tham số (M) | 27.36 |
| best.pt (MB) | 104.5 |
| Tổng iter | 20000 |
| sec/iter (đo đầu run) | 0.7615 |
| Giờ train (từ train_log) | 4.3 |

## 10. Hình

**Ma trận dự đoán, chuẩn hoá theo hàng (recall %)**

![Ma trận dự đoán, chuẩn hoá theo hàng (recall %)](../../../results/segformer_b2__gpu_12g__PHUBNREALS3/vis/cm_test_recall.png)

**Ma trận dự đoán, chuẩn hoá theo cột (precision %)**

![Ma trận dự đoán, chuẩn hoá theo cột (precision %)](../../../results/segformer_b2__gpu_12g__PHUBNREALS3/vis/cm_test_precision.png)

**Chênh lệch ma trận recall so với `segformer_b2__gpu_12g__PHUBNREAL` (xanh = tăng)**

![Chênh lệch ma trận recall so với `segformer_b2__gpu_12g__PHUBNREAL` (xanh = tăng)](../../../results/segformer_b2__gpu_12g__PHUBNREALS3/vis/cm_test_diff_vs_prev.png)

**Đường precision–recall từng class (nét liền = run này, nét đứt = run trước)**

![Đường precision–recall từng class (nét liền = run này, nét đứt = run trước)](../../../results/segformer_b2__gpu_12g__PHUBNREALS3/vis/pr_curves_test.png)

**Đường train**

![Đường train](../../../results/segformer_b2__gpu_12g__PHUBNREALS3/vis/train_curve.png)

**Per-class IoU (test)**

![Per-class IoU (test)](../../../results/segformer_b2__gpu_12g__PHUBNREALS3/vis/per_class_iou.png)

<!-- MANUAL: phần dưới dòng này viết tay, script giữ nguyên khi chạy lại -->
## 11. Nhận xét

- ...
