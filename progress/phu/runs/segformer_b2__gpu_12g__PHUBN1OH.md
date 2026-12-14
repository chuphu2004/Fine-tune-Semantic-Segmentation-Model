# segformer_b2__gpu_12g__PHUBN1OH

Sinh bởi `scripts/report_run.py` ngày 2026-12-12. Split cho bảng per-class / ma trận: `test`. Baseline: `segformer_b1__zeroshot`. Run trước: `segformer_b2__gpu_12g__PHU`.

## 1. Định danh

| Mục | Giá trị |
|---|---|
| Run | `segformer_b2__gpu_12g__PHUBN1OH` |
| Owner | PHUBN1OH |
| Ngày train xong | 2026-12-12 |
| Commit code | `11d0e6e-dirty` |
| GPU | NVIDIA GeForce RTX 3060 |
| Python | 3.12.10 (Windows) |
| torch | 2.14.1+cu130 cuda 13.0 cudnn 92400 |
| transformers | 5.24.1 |

## 2. Cấu hình

| Key | Giá trị |
|---|---|
| `run_name` | `segformer_b2__gpu_12g__PHUBN1OH` |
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
| `train.sec_per_iter` | `0.7686` |

## 3. Thay đổi so với run trước

| Key | segformer_b2__gpu_12g__PHU | segformer_b2__gpu_12g__PHUBN1OH |
|---|---|---|
| `train.sec_per_iter` | `0.8002` | `0.7686` |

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
| minival | 0.5602 | 0.6859 | 0.9096 | 0.6538 | 0.7421 | 0.6857 | +0.1503 | -0.0090 | -0.0052 |
| test | 0.6235 | 0.7711 | 0.9357 | 0.7196 | 0.7651 | 0.7401 | +0.1558 | -0.0092 | -0.0088 |
| test_tta | 0.6338 | 0.7840 | 0.9384 | 0.7253 | 0.7759 | 0.7482 | +0.1662 | -0.0071 | -0.0033 |

## 6. Per-class (test)

Thiểu số: P1/P2 theo README §0.4. % pixel = tỉ lệ pixel GT của class trên split này (bỏ 255).

| Class | Thiểu số | % pixel | IoU | Precision | Recall | F1 | AP | IoU run trước | Δ IoU | Δ AP | IoU baseline | Δ IoU vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| road |  | 25.02 | 0.9510 | 0.9761 | 0.9737 | 0.9749 | 0.9896 | 0.9532 | -0.0022 | -0.0025 | 0.9030 | +0.0480 |
| sidewalk |  | 2.37 | 0.6743 | 0.8337 | 0.7792 | 0.8055 | 0.8409 | 0.6791 | -0.0048 | +0.0045 | 0.4973 | +0.1770 |
| building |  | 17.25 | 0.8643 | 0.9244 | 0.9300 | 0.9272 | 0.9737 | 0.8678 | -0.0035 | -0.0002 | 0.7649 | +0.0994 |
| wall | P2 | 0.41 | 0.4620 | 0.6207 | 0.6437 | 0.6320 | 0.6177 | 0.4444 | +0.0176 | -0.0144 | 0.1262 | +0.3358 |
| fence |  | 0.93 | 0.5080 | 0.6666 | 0.6810 | 0.6737 | 0.7327 | 0.5379 | -0.0299 | -0.0228 | 0.2810 | +0.2270 |
| pole |  | 1.12 | 0.4766 | 0.7224 | 0.5835 | 0.6456 | 0.6917 | 0.4894 | -0.0127 | -0.0125 | 0.3604 | +0.1163 |
| traffic light | P2 | 0.16 | 0.5441 | 0.7412 | 0.6716 | 0.7047 | 0.7486 | 0.5583 | -0.0143 | -0.0101 | 0.3770 | +0.1670 |
| traffic sign | P2 | 0.27 | 0.5262 | 0.7542 | 0.6351 | 0.6895 | 0.7011 | 0.5580 | -0.0318 | -0.0389 | 0.3600 | +0.1662 |
| vegetation |  | 17.87 | 0.8698 | 0.9152 | 0.9461 | 0.9304 | 0.9745 | 0.8693 | +0.0006 | -0.0007 | 0.8184 | +0.0514 |
| terrain |  | 1.06 | 0.5067 | 0.7025 | 0.6451 | 0.6726 | 0.6981 | 0.5130 | -0.0063 | +0.0013 | 0.3784 | +0.1283 |
| sky |  | 20.75 | 0.9562 | 0.9804 | 0.9749 | 0.9776 | 0.9943 | 0.9553 | +0.0010 | -0.0010 | 0.9047 | +0.0515 |
| person | P2 | 0.32 | 0.6527 | 0.8627 | 0.7284 | 0.7899 | 0.8147 | 0.6532 | -0.0005 | +0.0014 | 0.5621 | +0.0906 |
| rider | P1 | 0.01 | 0.5263 | 0.7435 | 0.6431 | 0.6897 | 0.7411 | 0.5105 | +0.0158 | +0.0082 | 0.3582 | +0.1681 |
| car |  | 10.51 | 0.8955 | 0.9310 | 0.9591 | 0.9449 | 0.9760 | 0.9031 | -0.0076 | -0.0009 | 0.8342 | +0.0613 |
| truck |  | 1.18 | 0.5179 | 0.7773 | 0.6081 | 0.6824 | 0.6910 | 0.5695 | -0.0516 | -0.0430 | 0.2368 | +0.2810 |
| bus |  | 0.73 | 0.7881 | 0.9164 | 0.8492 | 0.8815 | 0.9299 | 0.8289 | -0.0408 | -0.0334 | 0.2681 | +0.5200 |
| train | P1 | 0.01 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0002 | 0.0000 | +0.0000 | +0.0000 | 0.0000 | +0.0000 |
| motorcycle | P1 | 0.03 | 0.5372 | 0.7500 | 0.6545 | 0.6990 | 0.7420 | 0.5667 | -0.0295 | -0.0383 | 0.4601 | +0.0771 |
| bicycle | P1 | 0.02 | 0.5888 | 0.7180 | 0.7659 | 0.7412 | 0.7935 | 0.5635 | +0.0253 | +0.0355 | 0.3948 | +0.1940 |

Trung bình trên 8 class thiểu số:

| Run | mean IoU | mean AP |
|---|---|---|
| segformer_b1__zeroshot | 0.3298 | 0.4880 |
| segformer_b2__gpu_12g__PHU | 0.4818 | 0.6519 |
| segformer_b2__gpu_12g__PHUBN1OH | 0.4797 | 0.6448 |

## 7. Top 10 cặp nhầm (test)

% = phần pixel GT của class bị dự đoán thành class kia.

| GT | Dự đoán | % pixel GT | % run trước |
|---|---|---|---|
| train | car | 70.84 | 70.85 |
| truck | car | 29.44 | 21.10 |
| terrain | vegetation | 19.90 | 16.20 |
| pole | building | 18.61 | 17.72 |
| motorcycle | car | 17.95 | 17.91 |
| person | building | 17.85 | 18.36 |
| traffic sign | building | 17.74 | 17.16 |
| traffic light | building | 16.44 | 15.06 |
| wall | building | 14.12 | 17.18 |
| sidewalk | road | 12.84 | 12.51 |

## 8. Lịch sử train (mỗi lần eval minival)

| iter | loss | lr | sec/iter | minival mIoU |  |
|---|---|---|---|---|---|
| 2000 | 1.1951 | 5.838e-05 | 0.7722 | 0.53207 |  |
| 4000 | 1.17807 | 5.190e-05 | 0.794 | 0.53601 |  |
| 6000 | 1.02189 | 4.541e-05 | 1.0889 | 0.55717 |  |
| 8000 | 1.11344 | 3.892e-05 | 0.7968 | 0.55061 |  |
| 10000 | 1.01919 | 3.244e-05 | 0.7749 | 0.56023 | best |
| 12000 | 1.00516 | 2.595e-05 | 0.7784 | 0.55613 |  |
| 14000 | 0.98018 | 1.946e-05 | 0.7952 | 0.55912 |  |
| 16000 | 1.00845 | 1.298e-05 | 0.7918 | 0.55292 |  |
| 18000 | 0.99975 | 6.490e-06 | 0.7657 | 0.55991 |  |
| 20000 | 1.01591 | 3.243e-09 | 0.7659 | 0.55882 |  |

## 9. Benchmark

`scripts/benchmark.py`: NVIDIA GeForce RTX 3060, bf16, batch 1, input 512×910 → output 720×1280, 100 lần đo.

| Mục | Không TTA | TTA (flip) |
|---|---|---|
| Latency mean (ms) | 45.03 | 84.3 |
| Latency p50 / p90 (ms) | 45.0 / 46.49 | 83.83 / 86.35 |
| FPS | 22.2 | 11.86 |
| Peak GPU memory (GB) | 1.06 | 1.07 |

| Mục | Giá trị |
|---|---|
| Tham số (M) | 27.36 |
| best.pt (MB) | 104.5 |
| Tổng iter | 20000 |
| sec/iter (đo đầu run) | 0.7686 |
| Giờ train (từ train_log) | 4.46 |

## 10. Hình

**Ma trận dự đoán, chuẩn hoá theo hàng (recall %)**

![Ma trận dự đoán, chuẩn hoá theo hàng (recall %)](../../../results/segformer_b2__gpu_12g__PHUBN1OH/vis/cm_test_recall.png)

**Ma trận dự đoán, chuẩn hoá theo cột (precision %)**

![Ma trận dự đoán, chuẩn hoá theo cột (precision %)](../../../results/segformer_b2__gpu_12g__PHUBN1OH/vis/cm_test_precision.png)

**Chênh lệch ma trận recall so với `segformer_b2__gpu_12g__PHU` (xanh = tăng)**

![Chênh lệch ma trận recall so với `segformer_b2__gpu_12g__PHU` (xanh = tăng)](../../../results/segformer_b2__gpu_12g__PHUBN1OH/vis/cm_test_diff_vs_prev.png)

**Đường precision–recall từng class (nét liền = run này, nét đứt = run trước)**

![Đường precision–recall từng class (nét liền = run này, nét đứt = run trước)](../../../results/segformer_b2__gpu_12g__PHUBN1OH/vis/pr_curves_test.png)

**Đường train**

![Đường train](../../../results/segformer_b2__gpu_12g__PHUBN1OH/vis/train_curve.png)

**Per-class IoU (test)**

![Per-class IoU (test)](../../../results/segformer_b2__gpu_12g__PHUBN1OH/vis/per_class_iou.png)

<!-- MANUAL: phần dưới dòng này viết tay, script giữ nguyên khi chạy lại -->
## 11. Nhận xét

- ...
