# segformer_b2__gpu_12g__PHUBNREALMSI

Sinh bởi `scripts/report_run.py` ngày 2026-12-12. Split cho bảng per-class / ma trận: `test`. Baseline: `segformer_b1__zeroshot`. Run trước: `segformer_b2__gpu_12g__PHUBNREAL`.

## 1. Định danh

| Mục | Giá trị |
|---|---|
| Run | `segformer_b2__gpu_12g__PHUBNREALMSI` |
| Owner | PHUBNREALMSI |
| Ngày train xong | 2026-12-12 |
| Commit code | `5e3a647-dirty` |
| GPU | NVIDIA GeForce RTX 3060 |
| Python | 3.12.10 (Windows) |
| torch | 2.14.1+cu130 cuda 13.0 cudnn 92400 |
| transformers | 5.24.1 |

## 2. Cấu hình

| Key | Giá trị |
|---|---|
| `run_name` | `segformer_b2__gpu_12g__PHUBNREALMSI` |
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
| `train.sec_per_iter` | `0.7669` |

## 3. Thay đổi so với run trước

| Key | segformer_b2__gpu_12g__PHUBNREAL | segformer_b2__gpu_12g__PHUBNREALMSI |
|---|---|---|
| `train.sec_per_iter` | `0.7617` | `0.7669` |

## 4. Dữ liệu

| Mục | Giá trị |
|---|---|
| Phiên bản dữ liệu (README §0.6) | `data_bn_fn1(mapillary sign->ignore)+realnight380` |
| Ảnh train | 6500 |
| Ảnh minival / test | 500 / 1000 |
| Lô dữ liệu thêm | không (chưa có lô Release) |

## 5. Tổng hợp chỉ số

mAP: AP theo pixel từ xác suất softmax (one-vs-rest, bỏ pixel 255), trung bình 19 class (`src/metrics.py`).

| Split | mIoU | mAP | Pixel acc | mAcc (mean recall) | Mean precision | Mean F1 | Δ mIoU vs baseline | Δ mIoU vs run trước | Δ mAP vs run trước |
|---|---|---|---|---|---|---|---|---|---|
| minival | 0.5618 | 0.6926 | 0.9094 | 0.6573 | 0.7374 | 0.6866 | +0.1519 | +0.0014 | -0.0048 |
| test | 0.6301 | 0.7805 | 0.9360 | 0.7293 | 0.7639 | 0.7445 | +0.1625 | -0.0009 | +0.0062 |
| test_tta | 0.6386 | 0.7891 | 0.9385 | 0.7341 | 0.7719 | 0.7509 | +0.1709 | -0.0017 | +0.0036 |

## 6. Per-class (test)

Thiểu số: P1/P2 theo README §0.4. % pixel = tỉ lệ pixel GT của class trên split này (bỏ 255).

| Class | Thiểu số | % pixel | IoU | Precision | Recall | F1 | AP | IoU run trước | Δ IoU | Δ AP | IoU baseline | Δ IoU vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| road |  | 25.02 | 0.9533 | 0.9768 | 0.9754 | 0.9761 | 0.9893 | 0.9539 | -0.0007 | -0.0009 | 0.9030 | +0.0503 |
| sidewalk |  | 2.37 | 0.6853 | 0.8469 | 0.7823 | 0.8133 | 0.8529 | 0.6866 | -0.0013 | +0.0110 | 0.4973 | +0.1880 |
| building |  | 17.25 | 0.8657 | 0.9151 | 0.9412 | 0.9280 | 0.9733 | 0.8683 | -0.0026 | -0.0009 | 0.7649 | +0.1007 |
| wall | P2 | 0.41 | 0.3988 | 0.6125 | 0.5333 | 0.5702 | 0.6124 | 0.3797 | +0.0191 | +0.0603 | 0.1262 | +0.2725 |
| fence |  | 0.93 | 0.5041 | 0.6553 | 0.6860 | 0.6703 | 0.7310 | 0.5091 | -0.0050 | +0.0194 | 0.2810 | +0.2231 |
| pole |  | 1.12 | 0.4895 | 0.7207 | 0.6041 | 0.6573 | 0.7030 | 0.4882 | +0.0013 | +0.0003 | 0.3604 | +0.1292 |
| traffic light | P2 | 0.16 | 0.5522 | 0.7566 | 0.6715 | 0.7115 | 0.7615 | 0.5637 | -0.0115 | +0.0069 | 0.3770 | +0.1752 |
| traffic sign | P2 | 0.27 | 0.5458 | 0.8077 | 0.6274 | 0.7062 | 0.7336 | 0.5338 | +0.0120 | +0.0225 | 0.3600 | +0.1859 |
| vegetation |  | 17.87 | 0.8698 | 0.9229 | 0.9380 | 0.9304 | 0.9752 | 0.8697 | +0.0001 | +0.0016 | 0.8184 | +0.0514 |
| terrain |  | 1.06 | 0.5200 | 0.7057 | 0.6639 | 0.6842 | 0.7291 | 0.5050 | +0.0150 | +0.0299 | 0.3784 | +0.1416 |
| sky |  | 20.75 | 0.9572 | 0.9820 | 0.9743 | 0.9781 | 0.9948 | 0.9568 | +0.0004 | -0.0001 | 0.9047 | +0.0524 |
| person | P2 | 0.32 | 0.6499 | 0.8640 | 0.7240 | 0.7878 | 0.8229 | 0.6534 | -0.0036 | +0.0045 | 0.5621 | +0.0878 |
| rider | P1 | 0.01 | 0.5243 | 0.6600 | 0.7182 | 0.6879 | 0.7498 | 0.5579 | -0.0337 | +0.0034 | 0.3582 | +0.1660 |
| car |  | 10.51 | 0.8888 | 0.9498 | 0.9326 | 0.9411 | 0.9807 | 0.9007 | -0.0120 | +0.0014 | 0.8342 | +0.0546 |
| truck |  | 1.18 | 0.5360 | 0.6467 | 0.7580 | 0.6980 | 0.7148 | 0.5509 | -0.0148 | -0.0140 | 0.2368 | +0.2992 |
| bus |  | 0.73 | 0.8444 | 0.9302 | 0.9015 | 0.9156 | 0.9676 | 0.8350 | +0.0094 | +0.0039 | 0.2681 | +0.5763 |
| train | P1 | 0.01 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0005 | 0.0000 | +0.0000 | +0.0003 | 0.0000 | +0.0000 |
| motorcycle | P1 | 0.03 | 0.5835 | 0.7668 | 0.7094 | 0.7370 | 0.7674 | 0.5689 | +0.0146 | +0.0022 | 0.4601 | +0.1234 |
| bicycle | P1 | 0.02 | 0.6041 | 0.7943 | 0.7161 | 0.7532 | 0.7705 | 0.6087 | -0.0046 | -0.0337 | 0.3948 | +0.2093 |

Trung bình trên 8 class thiểu số:

| Run | mean IoU | mean AP |
|---|---|---|
| segformer_b1__zeroshot | 0.3298 | 0.4880 |
| segformer_b2__gpu_12g__PHUBNREAL | 0.4833 | 0.6440 |
| segformer_b2__gpu_12g__PHUBNREALMSI | 0.4823 | 0.6523 |

## 7. Top 10 cặp nhầm (test)

% = phần pixel GT của class bị dự đoán thành class kia.

| GT | Dự đoán | % pixel GT | % run trước |
|---|---|---|---|
| train | car | 70.81 | 70.93 |
| traffic sign | building | 19.47 | 16.53 |
| person | building | 18.99 | 18.73 |
| terrain | vegetation | 18.98 | 18.12 |
| wall | fence | 18.71 | 20.00 |
| pole | building | 18.27 | 18.43 |
| traffic light | building | 17.55 | 15.09 |
| wall | building | 17.36 | 15.36 |
| truck | car | 15.56 | 25.15 |
| sidewalk | road | 12.89 | 11.83 |

## 8. Lịch sử train (mỗi lần eval minival)

| iter | loss | lr | sec/iter | minival mIoU |  |
|---|---|---|---|---|---|
| 2000 | 1.18907 | 5.838e-05 | 0.7672 | 0.52204 |  |
| 4000 | 1.14845 | 5.190e-05 | 0.7661 | 0.54041 |  |
| 6000 | 1.1662 | 4.541e-05 | 0.7715 | 0.53252 |  |
| 8000 | 1.17293 | 3.892e-05 | 0.7664 | 0.55736 |  |
| 10000 | 1.06454 | 3.244e-05 | 0.7669 | 0.5514 |  |
| 12000 | 1.00544 | 2.595e-05 | 0.7665 | 0.56178 | best |
| 14000 | 1.04207 | 1.946e-05 | 0.772 | 0.555 |  |
| 16000 | 1.01012 | 1.298e-05 | 0.7667 | 0.54851 |  |
| 18000 | 0.95404 | 6.490e-06 | 0.7694 | 0.56055 |  |
| 20000 | 0.98967 | 3.243e-09 | 0.7664 | 0.55481 |  |

## 9. Benchmark

`scripts/benchmark.py`: NVIDIA GeForce RTX 3060, bf16, batch 1, input 512×910 → output 720×1280, 100 lần đo.

| Mục | Không TTA | TTA (flip) |
|---|---|---|
| Latency mean (ms) | 45.84 | 85.69 |
| Latency p50 / p90 (ms) | 45.79 / 47.67 | 84.89 / 87.71 |
| FPS | 21.81 | 11.67 |
| Peak GPU memory (GB) | 1.06 | 1.07 |

| Mục | Giá trị |
|---|---|
| Tham số (M) | 27.36 |
| best.pt (MB) | 104.5 |
| Tổng iter | 20000 |
| sec/iter (đo đầu run) | 0.7669 |
| Giờ train (từ train_log) | 4.28 |

## 10. Hình

**Ma trận dự đoán, chuẩn hoá theo hàng (recall %)**

![Ma trận dự đoán, chuẩn hoá theo hàng (recall %)](../../../results/segformer_b2__gpu_12g__PHUBNREALMSI/vis/cm_test_recall.png)

**Ma trận dự đoán, chuẩn hoá theo cột (precision %)**

![Ma trận dự đoán, chuẩn hoá theo cột (precision %)](../../../results/segformer_b2__gpu_12g__PHUBNREALMSI/vis/cm_test_precision.png)

**Chênh lệch ma trận recall so với `segformer_b2__gpu_12g__PHUBNREAL` (xanh = tăng)**

![Chênh lệch ma trận recall so với `segformer_b2__gpu_12g__PHUBNREAL` (xanh = tăng)](../../../results/segformer_b2__gpu_12g__PHUBNREALMSI/vis/cm_test_diff_vs_prev.png)

**Đường precision–recall từng class (nét liền = run này, nét đứt = run trước)**

![Đường precision–recall từng class (nét liền = run này, nét đứt = run trước)](../../../results/segformer_b2__gpu_12g__PHUBNREALMSI/vis/pr_curves_test.png)

**Đường train**

![Đường train](../../../results/segformer_b2__gpu_12g__PHUBNREALMSI/vis/train_curve.png)

**Per-class IoU (test)**

![Per-class IoU (test)](../../../results/segformer_b2__gpu_12g__PHUBNREALMSI/vis/per_class_iou.png)

<!-- MANUAL: phần dưới dòng này viết tay, script giữ nguyên khi chạy lại -->
## 11. Nhận xét

- ...
