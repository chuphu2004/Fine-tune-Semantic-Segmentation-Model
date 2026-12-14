# segformer_b2__gpu_12g__PHUBNREALW

Sinh bởi `scripts/report_run.py` ngày 2026-12-12. Split cho bảng per-class / ma trận: `test`. Baseline: `segformer_b1__zeroshot`. Run trước: `segformer_b2__gpu_12g__PHUBNREAL`.

## 1. Định danh

| Mục | Giá trị |
|---|---|
| Run | `segformer_b2__gpu_12g__PHUBNREALW` |
| Owner | PHUBNREALW |
| Ngày train xong | 2026-12-12 |
| Commit code | `11d0e6e-dirty` |
| GPU | NVIDIA GeForce RTX 3060 |
| Python | 3.12.10 (Windows) |
| torch | 2.14.1+cu130 cuda 13.0 cudnn 92400 |
| transformers | 5.24.1 |

## 2. Cấu hình

| Key | Giá trị |
|---|---|
| `run_name` | `segformer_b2__gpu_12g__PHUBNREALW` |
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
| `model.class_weight_power` | `0.5` |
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
| `train.sec_per_iter` | `0.7638` |

## 3. Thay đổi so với run trước

| Key | segformer_b2__gpu_12g__PHUBNREAL | segformer_b2__gpu_12g__PHUBNREALW |
|---|---|---|
| `model.class_weight_power` | `0` | `0.5` |
| `train.sec_per_iter` | `0.7617` | `0.7638` |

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
| minival | 0.5568 | 0.6961 | 0.9062 | 0.6825 | 0.6928 | 0.6833 | +0.1469 | -0.0036 | -0.0013 |
| test | 0.6269 | 0.7769 | 0.9344 | 0.7640 | 0.7242 | 0.7425 | +0.1592 | -0.0042 | +0.0026 |
| test_tta | 0.6368 | 0.7884 | 0.9370 | 0.7693 | 0.7337 | 0.7501 | +0.1691 | -0.0035 | +0.0029 |

## 6. Per-class (test)

Thiểu số: P1/P2 theo README §0.4. % pixel = tỉ lệ pixel GT của class trên split này (bỏ 255).

| Class | Thiểu số | % pixel | IoU | Precision | Recall | F1 | AP | IoU run trước | Δ IoU | Δ AP | IoU baseline | Δ IoU vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| road |  | 25.02 | 0.9493 | 0.9830 | 0.9651 | 0.9740 | 0.9903 | 0.9539 | -0.0046 | +0.0001 | 0.9030 | +0.0463 |
| sidewalk |  | 2.37 | 0.6742 | 0.7864 | 0.8254 | 0.8054 | 0.8461 | 0.6866 | -0.0124 | +0.0042 | 0.4973 | +0.1769 |
| building |  | 17.25 | 0.8645 | 0.9291 | 0.9256 | 0.9273 | 0.9727 | 0.8683 | -0.0037 | -0.0015 | 0.7649 | +0.0996 |
| wall | P2 | 0.41 | 0.4302 | 0.5701 | 0.6368 | 0.6016 | 0.6044 | 0.3797 | +0.0505 | +0.0523 | 0.1262 | +0.3040 |
| fence |  | 0.93 | 0.5124 | 0.6507 | 0.7069 | 0.6776 | 0.7242 | 0.5091 | +0.0033 | +0.0125 | 0.2810 | +0.2314 |
| pole |  | 1.12 | 0.4870 | 0.6015 | 0.7190 | 0.6550 | 0.7049 | 0.4882 | -0.0012 | +0.0022 | 0.3604 | +0.1267 |
| traffic light | P2 | 0.16 | 0.5556 | 0.6590 | 0.7798 | 0.7143 | 0.7609 | 0.5637 | -0.0081 | +0.0063 | 0.3770 | +0.1785 |
| traffic sign | P2 | 0.27 | 0.4901 | 0.5978 | 0.7311 | 0.6578 | 0.7094 | 0.5338 | -0.0438 | -0.0017 | 0.3600 | +0.1301 |
| vegetation |  | 17.87 | 0.8692 | 0.9317 | 0.9284 | 0.9300 | 0.9741 | 0.8697 | -0.0005 | +0.0004 | 0.8184 | +0.0509 |
| terrain |  | 1.06 | 0.5193 | 0.6403 | 0.7333 | 0.6836 | 0.7182 | 0.5050 | +0.0143 | +0.0191 | 0.3784 | +0.1410 |
| sky |  | 20.75 | 0.9557 | 0.9833 | 0.9715 | 0.9773 | 0.9949 | 0.9568 | -0.0011 | +0.0001 | 0.9047 | +0.0509 |
| person | P2 | 0.32 | 0.6412 | 0.7886 | 0.7743 | 0.7814 | 0.8194 | 0.6534 | -0.0122 | +0.0010 | 0.5621 | +0.0791 |
| rider | P1 | 0.01 | 0.5548 | 0.6907 | 0.7381 | 0.7136 | 0.7499 | 0.5579 | -0.0032 | +0.0035 | 0.3582 | +0.1965 |
| car |  | 10.51 | 0.8993 | 0.9390 | 0.9551 | 0.9470 | 0.9782 | 0.9007 | -0.0014 | -0.0010 | 0.8342 | +0.0651 |
| truck |  | 1.18 | 0.5657 | 0.7251 | 0.7202 | 0.7227 | 0.7247 | 0.5509 | +0.0149 | -0.0041 | 0.2368 | +0.3289 |
| bus |  | 0.73 | 0.8191 | 0.9216 | 0.8804 | 0.9005 | 0.9506 | 0.8350 | -0.0159 | -0.0131 | 0.2681 | +0.5510 |
| train | P1 | 0.01 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0002 | 0.0000 | +0.0000 | +0.0000 | 0.0000 | +0.0000 |
| motorcycle | P1 | 0.03 | 0.5435 | 0.6881 | 0.7212 | 0.7043 | 0.7508 | 0.5689 | -0.0254 | -0.0144 | 0.4601 | +0.0834 |
| bicycle | P1 | 0.02 | 0.5791 | 0.6742 | 0.8042 | 0.7335 | 0.7878 | 0.6087 | -0.0296 | -0.0164 | 0.3948 | +0.1843 |

Trung bình trên 8 class thiểu số:

| Run | mean IoU | mean AP |
|---|---|---|
| segformer_b1__zeroshot | 0.3298 | 0.4880 |
| segformer_b2__gpu_12g__PHUBNREAL | 0.4833 | 0.6440 |
| segformer_b2__gpu_12g__PHUBNREALW | 0.4743 | 0.6478 |

## 7. Top 10 cặp nhầm (test)

% = phần pixel GT của class bị dự đoán thành class kia.

| GT | Dự đoán | % pixel GT | % run trước |
|---|---|---|---|
| train | car | 70.83 | 70.93 |
| truck | car | 19.43 | 25.15 |
| person | building | 15.42 | 18.73 |
| motorcycle | car | 13.92 | 17.47 |
| wall | building | 13.14 | 15.36 |
| wall | fence | 12.91 | 20.00 |
| pole | building | 12.85 | 18.43 |
| terrain | vegetation | 10.74 | 18.12 |
| traffic sign | building | 10.63 | 16.53 |
| sidewalk | road | 9.64 | 11.83 |

## 8. Lịch sử train (mỗi lần eval minival)

| iter | loss | lr | sec/iter | minival mIoU |  |
|---|---|---|---|---|---|
| 2000 | 1.24618 | 5.838e-05 | 0.7668 | 0.51754 |  |
| 4000 | 1.22396 | 5.190e-05 | 0.7664 | 0.53081 |  |
| 6000 | 1.21964 | 4.541e-05 | 0.7688 | 0.53424 |  |
| 8000 | 1.18403 | 3.892e-05 | 0.7671 | 0.53664 |  |
| 10000 | 1.12185 | 3.244e-05 | 0.7808 | 0.55136 |  |
| 12000 | 1.06617 | 2.595e-05 | 0.7816 | 0.55671 |  |
| 14000 | 1.08692 | 1.946e-05 | 0.7664 | 0.54874 |  |
| 16000 | 1.0652 | 1.298e-05 | 0.768 | 0.54015 |  |
| 18000 | 1.01429 | 6.490e-06 | 0.7703 | 0.55683 | best |
| 20000 | 1.02088 | 3.243e-09 | 0.7684 | 0.55581 |  |

## 9. Benchmark

`scripts/benchmark.py`: NVIDIA GeForce RTX 3060, bf16, batch 1, input 512×910 → output 720×1280, 100 lần đo.

| Mục | Không TTA | TTA (flip) |
|---|---|---|
| Latency mean (ms) | 53.37 | 88.41 |
| Latency p50 / p90 (ms) | 52.95 / 66.62 | 84.93 / 95.48 |
| FPS | 18.74 | 11.31 |
| Peak GPU memory (GB) | 1.06 | 1.07 |

| Mục | Giá trị |
|---|---|
| Tham số (M) | 27.36 |
| best.pt (MB) | 104.5 |
| Tổng iter | 20000 |
| sec/iter (đo đầu run) | 0.7638 |
| Giờ train (từ train_log) | 4.39 |

## 10. Hình

**Ma trận dự đoán, chuẩn hoá theo hàng (recall %)**

![Ma trận dự đoán, chuẩn hoá theo hàng (recall %)](../../../results/segformer_b2__gpu_12g__PHUBNREALW/vis/cm_test_recall.png)

**Ma trận dự đoán, chuẩn hoá theo cột (precision %)**

![Ma trận dự đoán, chuẩn hoá theo cột (precision %)](../../../results/segformer_b2__gpu_12g__PHUBNREALW/vis/cm_test_precision.png)

**Chênh lệch ma trận recall so với `segformer_b2__gpu_12g__PHUBNREAL` (xanh = tăng)**

![Chênh lệch ma trận recall so với `segformer_b2__gpu_12g__PHUBNREAL` (xanh = tăng)](../../../results/segformer_b2__gpu_12g__PHUBNREALW/vis/cm_test_diff_vs_prev.png)

**Đường precision–recall từng class (nét liền = run này, nét đứt = run trước)**

![Đường precision–recall từng class (nét liền = run này, nét đứt = run trước)](../../../results/segformer_b2__gpu_12g__PHUBNREALW/vis/pr_curves_test.png)

**Đường train**

![Đường train](../../../results/segformer_b2__gpu_12g__PHUBNREALW/vis/train_curve.png)

**Per-class IoU (test)**

![Per-class IoU (test)](../../../results/segformer_b2__gpu_12g__PHUBNREALW/vis/per_class_iou.png)

<!-- MANUAL: phần dưới dòng này viết tay, script giữ nguyên khi chạy lại -->
## 11. Nhận xét

- ...
