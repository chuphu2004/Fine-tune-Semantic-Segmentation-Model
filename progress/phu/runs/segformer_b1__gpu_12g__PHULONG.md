# segformer_b1__gpu_12g__PHULONG

Sinh bởi `scripts/report_run.py` ngày 2026-12-06. Split cho bảng per-class / ma trận: `test`. Baseline: `segformer_b1__zeroshot`. Run trước: `segformer_b1__gpu_12g__PHUOH`.

## 1. Định danh

| Mục | Giá trị |
|---|---|
| Run | `segformer_b1__gpu_12g__PHULONG` |
| Owner | PHULONG |
| Ngày train xong | 2026-12-06 |
| Commit code | `09d6200-dirty` |
| GPU | NVIDIA GeForce RTX 3060 |
| Python | 3.12.10 (Windows) |
| torch | 2.14.1+cu130 cuda 13.0 cudnn 92400 |
| transformers | 5.24.1 |

## 2. Cấu hình

| Key | Giá trị |
|---|---|
| `run_name` | `segformer_b1__gpu_12g__PHULONG` |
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
| `hw.max_iters` | `40000` |
| `hw.eval_interval` | `2000` |
| `hw.ckpt_root` | `checkpoints` |
| `train.total_iters` | `40000` |
| `train.sec_per_iter` | `0.3707` |

## 3. Thay đổi so với run trước

| Key | segformer_b1__gpu_12g__PHUOH | segformer_b1__gpu_12g__PHULONG |
|---|---|---|
| `hw.max_iters` | `20000` | `40000` |
| `train.sec_per_iter` | `0.358` | `0.3707` |
| `train.total_iters` | `20000` | `40000` |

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
| minival | 0.5490 | 0.6784 | 0.9058 | 0.6373 | 0.7358 | 0.6752 | +0.1391 | -0.0016 | -0.0058 |
| test | 0.6052 | 0.7506 | 0.9331 | 0.6938 | 0.7607 | 0.7224 | +0.1375 | +0.0010 | +0.0073 |
| test_tta | 0.6163 | 0.7684 | 0.9360 | 0.7015 | 0.7717 | 0.7314 | +0.1486 | +0.0006 | +0.0050 |

## 6. Per-class (test)

Thiểu số: P1/P2 theo README §0.4. % pixel = tỉ lệ pixel GT của class trên split này (bỏ 255).

| Class | Thiểu số | % pixel | IoU | Precision | Recall | F1 | AP | IoU run trước | Δ IoU | Δ AP | IoU baseline | Δ IoU vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| road |  | 25.02 | 0.9492 | 0.9766 | 0.9712 | 0.9739 | 0.9907 | 0.9497 | -0.0005 | +0.0016 | 0.9030 | +0.0462 |
| sidewalk |  | 2.37 | 0.6636 | 0.8080 | 0.7877 | 0.7978 | 0.8350 | 0.6604 | +0.0031 | +0.0010 | 0.4973 | +0.1663 |
| building |  | 17.25 | 0.8594 | 0.9165 | 0.9324 | 0.9244 | 0.9708 | 0.8553 | +0.0041 | +0.0012 | 0.7649 | +0.0945 |
| wall | P2 | 0.41 | 0.3031 | 0.5666 | 0.3946 | 0.4652 | 0.4394 | 0.3076 | -0.0045 | +0.0107 | 0.1262 | +0.1769 |
| fence |  | 0.93 | 0.4858 | 0.6524 | 0.6554 | 0.6539 | 0.6194 | 0.4772 | +0.0086 | +0.0357 | 0.2810 | +0.2047 |
| pole |  | 1.12 | 0.4563 | 0.7106 | 0.5604 | 0.6266 | 0.6592 | 0.4501 | +0.0062 | +0.0110 | 0.3604 | +0.0959 |
| traffic light | P2 | 0.16 | 0.5361 | 0.7429 | 0.6581 | 0.6980 | 0.7304 | 0.5130 | +0.0230 | +0.0314 | 0.3770 | +0.1590 |
| traffic sign | P2 | 0.27 | 0.5218 | 0.8096 | 0.5948 | 0.6858 | 0.7182 | 0.5010 | +0.0209 | +0.0165 | 0.3600 | +0.1619 |
| vegetation |  | 17.87 | 0.8628 | 0.9119 | 0.9412 | 0.9263 | 0.9691 | 0.8617 | +0.0011 | -0.0036 | 0.8184 | +0.0444 |
| terrain |  | 1.06 | 0.4921 | 0.6937 | 0.6287 | 0.6596 | 0.7033 | 0.5048 | -0.0127 | -0.0027 | 0.3784 | +0.1137 |
| sky |  | 20.75 | 0.9522 | 0.9784 | 0.9727 | 0.9755 | 0.9944 | 0.9530 | -0.0007 | +0.0003 | 0.9047 | +0.0475 |
| person | P2 | 0.32 | 0.6295 | 0.8285 | 0.7238 | 0.7726 | 0.7981 | 0.6232 | +0.0062 | +0.0012 | 0.5621 | +0.0674 |
| rider | P1 | 0.01 | 0.4087 | 0.7303 | 0.4813 | 0.5802 | 0.6623 | 0.4620 | -0.0533 | +0.0039 | 0.3582 | +0.0504 |
| car |  | 10.51 | 0.8946 | 0.9305 | 0.9587 | 0.9444 | 0.9741 | 0.8903 | +0.0043 | -0.0001 | 0.8342 | +0.0605 |
| truck |  | 1.18 | 0.5483 | 0.8038 | 0.6329 | 0.7082 | 0.7371 | 0.5254 | +0.0228 | +0.0354 | 0.2368 | +0.3114 |
| bus |  | 0.73 | 0.8235 | 0.9140 | 0.8926 | 0.9032 | 0.9581 | 0.8147 | +0.0087 | +0.0037 | 0.2681 | +0.5553 |
| train | P1 | 0.01 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0003 | 0.0000 | +0.0000 | -0.0002 | 0.0000 | +0.0000 |
| motorcycle | P1 | 0.03 | 0.5493 | 0.7857 | 0.6460 | 0.7091 | 0.7542 | 0.5645 | -0.0152 | -0.0108 | 0.4601 | +0.0892 |
| bicycle | P1 | 0.02 | 0.5624 | 0.6926 | 0.7496 | 0.7200 | 0.7464 | 0.5662 | -0.0038 | +0.0017 | 0.3948 | +0.1677 |

Trung bình trên 8 class thiểu số:

| Run | mean IoU | mean AP |
|---|---|---|
| segformer_b1__zeroshot | 0.3298 | 0.4880 |
| segformer_b1__gpu_12g__PHUOH | 0.4422 | 0.5994 |
| segformer_b1__gpu_12g__PHULONG | 0.4389 | 0.6062 |

## 7. Top 10 cặp nhầm (test)

% = phần pixel GT của class bị dự đoán thành class kia.

| GT | Dự đoán | % pixel GT | % run trước |
|---|---|---|---|
| train | car | 71.31 | 70.96 |
| wall | fence | 25.76 | 26.03 |
| truck | car | 25.01 | 26.78 |
| traffic sign | building | 21.59 | 23.80 |
| wall | building | 20.70 | 19.90 |
| motorcycle | car | 20.57 | 18.29 |
| pole | building | 20.44 | 21.51 |
| terrain | vegetation | 20.14 | 17.70 |
| rider | person | 18.89 | 11.46 |
| person | building | 17.79 | 18.58 |

## 8. Lịch sử train (mỗi lần eval minival)

| iter | loss | lr | sec/iter | minival mIoU |  |
|---|---|---|---|---|---|
| 2000 | 1.17546 | 5.922e-05 | 0.3735 | 0.50678 |  |
| 4000 | 1.20863 | 5.611e-05 | 0.3782 | 0.52245 |  |
| 6000 | 1.12683 | 5.299e-05 | 0.3695 | 0.52508 |  |
| 8000 | 1.0961 | 4.987e-05 | 0.3727 | 0.51673 |  |
| 10000 | 1.08933 | 4.675e-05 | 0.3703 | 0.52583 |  |
| 12000 | 1.03486 | 4.364e-05 | 0.3758 | 0.52998 |  |
| 14000 | 1.01268 | 4.052e-05 | 0.3737 | 0.52963 |  |
| 16000 | 1.01542 | 3.740e-05 | 0.3938 | 0.53819 |  |
| 18000 | 0.96159 | 3.429e-05 | 0.3842 | 0.54155 |  |
| 20000 | 0.96458 | 3.117e-05 | 0.3935 | 0.54854 |  |
| 22000 | 0.97651 | 2.805e-05 | 0.3912 | 0.53026 |  |
| 24000 | 0.96698 | 2.494e-05 | 0.4053 | 0.52771 |  |
| 26000 | 0.95243 | 2.182e-05 | 0.3839 | 0.53226 |  |
| 28000 | 0.95782 | 1.870e-05 | 0.4018 | 0.53693 |  |
| 30000 | 0.95935 | 1.559e-05 | 0.3835 | 0.5408 |  |
| 32000 | 0.94448 | 1.247e-05 | 0.383 | 0.54766 |  |
| 34000 | 0.96168 | 9.352e-06 | 0.4014 | 0.54122 |  |
| 36000 | 0.94508 | 6.235e-06 | 0.4007 | 0.54898 | best |
| 38000 | 0.93137 | 3.118e-06 | 0.4002 | 0.54491 |  |
| 40000 | 0.92347 | 1.558e-09 | 0.411 | 0.54609 |  |

## 9. Benchmark

`scripts/benchmark.py`: NVIDIA GeForce RTX 3060, bf16, batch 1, input 512×910 → output 720×1280, 100 lần đo.

| Mục | Không TTA | TTA (flip) |
|---|---|---|
| Latency mean (ms) | 21.05 | 40.05 |
| Latency p50 / p90 (ms) | 21.38 / 22.23 | 39.78 / 41.27 |
| FPS | 47.5 | 24.97 |
| Peak GPU memory (GB) | 0.4 | 0.4 |

| Mục | Giá trị |
|---|---|
| Tham số (M) | 13.68 |
| best.pt (MB) | 52.3 |
| Tổng iter | 40000 |
| sec/iter (đo đầu run) | 0.3707 |
| Giờ train (từ train_log) | 4.35 |

## 10. Hình

**Ma trận dự đoán, chuẩn hoá theo hàng (recall %)**

![Ma trận dự đoán, chuẩn hoá theo hàng (recall %)](../../../results/segformer_b1__gpu_12g__PHULONG/vis/cm_test_recall.png)

**Ma trận dự đoán, chuẩn hoá theo cột (precision %)**

![Ma trận dự đoán, chuẩn hoá theo cột (precision %)](../../../results/segformer_b1__gpu_12g__PHULONG/vis/cm_test_precision.png)

**Chênh lệch ma trận recall so với `segformer_b1__gpu_12g__PHUOH` (xanh = tăng)**

![Chênh lệch ma trận recall so với `segformer_b1__gpu_12g__PHUOH` (xanh = tăng)](../../../results/segformer_b1__gpu_12g__PHULONG/vis/cm_test_diff_vs_prev.png)

**Đường precision–recall từng class (nét liền = run này, nét đứt = run trước)**

![Đường precision–recall từng class (nét liền = run này, nét đứt = run trước)](../../../results/segformer_b1__gpu_12g__PHULONG/vis/pr_curves_test.png)

**Đường train**

![Đường train](../../../results/segformer_b1__gpu_12g__PHULONG/vis/train_curve.png)

**Per-class IoU (test)**

![Per-class IoU (test)](../../../results/segformer_b1__gpu_12g__PHULONG/vis/per_class_iou.png)

<!-- MANUAL: phần dưới dòng này viết tay, script giữ nguyên khi chạy lại -->
## 11. Nhận xét

- Chỉ đổi một thứ so với PHUOH: `hw.max_iters` 20000 sang 40000 (loss `ohem`, `base_short` 512 giữ nguyên). LR poly về 0 tại 40000, nên ở iter 20000 LR vẫn còn 3.1e-5. Lý do: ở PHU và PHUW minival còn tăng tới cuối run 20000 iter.
- minival tốt nhất 0.5490 ở iter 36000 (−0.0016 so với PHUOH 0.5506). Queue giữ BEST_B1 = PHUOH.
- Đường minival: 0.5485 ở iter 20000, tụt còn 0.5303 / 0.5277 ở iter 22000 / 24000, rồi hồi về 0.541–0.549 từ iter 30000. Gấp đôi số iter không vượt được mức ~0.55 của B1 trên `data_v0`.
- Lại do `train`: IoU minival 0.157 (PHUOH) xuống 0.000, tức −0.0083 mIoU. Bỏ `train` ra: 0.5795 so với 0.5725 (+0.0070), tức trên 18 class còn lại PHULONG tốt hơn và quyết định sẽ đảo ngược.
- Test (chỉ để báo cáo): mIoU 0.6052 (+0.0010), TTA 0.6163 (+0.0006, cao nhất trong các run B1), mAP 0.7506 (+0.0073).
- Per-class test IoU tăng: `traffic light` +0.0230, `truck` +0.0228, `traffic sign` +0.0209, `bus` +0.0087, `fence` +0.0086, `pole` +0.0062, `person` +0.0062.
- Giảm: `rider` −0.0533 (recall 0.596 xuống 0.481, `rider`→`person` 11.46% lên 18.89%), `motorcycle` −0.0152 (`motorcycle`→`car` 18.29% lên 20.57%), `terrain` −0.0127 (`terrain`→`vegetation` 17.70% lên 20.14%), `wall` −0.0045. `train` vẫn 0.
- 8 class thiểu số: mean IoU 0.4422 xuống 0.4389, mean AP 0.5994 lên 0.6062.
- AP hồi lại một phần so với PHUOH (`fence` +0.0357, `truck` +0.0354, `traffic light` +0.0314), nhưng vẫn dưới run 1 `ce` (0.7506 so với 0.7584).
- Chi phí: 4.35 h train (2.15 lần PHUOH) cho +0.0010 test mIoU. sec/iter 0.371 đo đầu run, trung bình 0.392 cả run. Suy luận không đổi (21.05 ms / 47.5 FPS).

### Kết luận và việc tiếp theo

- Theo luật minival: giữ PHUOH, không dùng 40000 iter.
- Minival dao động khoảng ±0.01 giữa các lần eval, nên −0.0016 cũng như +0.0010 trên test đều không có ý nghĩa. Train lâu hơn với B1 không đáng thêm 2.3 h.
- Bước tiếp: đổi sang model lớn hơn (`segformer_b2`) thay vì train lâu hơn.
