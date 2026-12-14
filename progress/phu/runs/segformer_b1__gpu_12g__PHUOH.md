# segformer_b1__gpu_12g__PHUOH

Sinh bởi `scripts/report_run.py` ngày 2026-12-06. Split cho bảng per-class / ma trận: `test`. Baseline: `segformer_b1__zeroshot`. Run trước: `segformer_b1__gpu_12g__PHU`.

## 1. Định danh

| Mục | Giá trị |
|---|---|
| Run | `segformer_b1__gpu_12g__PHUOH` |
| Owner | PHUOH |
| Ngày train xong | 2026-12-06 |
| Commit code | `09d6200-dirty` |
| GPU | NVIDIA GeForce RTX 3060 |
| Python | 3.12.10 (Windows) |
| torch | 2.14.1+cu130 cuda 13.0 cudnn 92400 |
| transformers | 5.24.1 |

## 2. Cấu hình

| Key | Giá trị |
|---|---|
| `run_name` | `segformer_b1__gpu_12g__PHUOH` |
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
| `hw.max_iters` | `20000` |
| `hw.eval_interval` | `2000` |
| `hw.ckpt_root` | `checkpoints` |
| `train.total_iters` | `20000` |
| `train.sec_per_iter` | `0.358` |

## 3. Thay đổi so với run trước

| Key | segformer_b1__gpu_12g__PHU | segformer_b1__gpu_12g__PHUOH |
|---|---|---|
| `model.loss` | `ce` | `ohem` |
| `model.ohem_min_kept` | `—` | `100000` |
| `model.ohem_thresh` | `—` | `0.7` |
| `train.sec_per_iter` | `0.3612` | `0.358` |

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
| minival | 0.5506 | 0.6842 | 0.9051 | 0.6369 | 0.7829 | 0.6822 | +0.1407 | +0.0009 | -0.0069 |
| test | 0.6042 | 0.7433 | 0.9322 | 0.6926 | 0.7597 | 0.7221 | +0.1365 | -0.0024 | -0.0152 |
| test_tta | 0.6157 | 0.7634 | 0.9351 | 0.6997 | 0.7727 | 0.7317 | +0.1480 | -0.0002 | -0.0086 |

## 6. Per-class (test)

Thiểu số: P1/P2 theo README §0.4. % pixel = tỉ lệ pixel GT của class trên split này (bỏ 255).

| Class | Thiểu số | % pixel | IoU | Precision | Recall | F1 | AP | IoU run trước | Δ IoU | Δ AP | IoU baseline | Δ IoU vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| road |  | 25.02 | 0.9497 | 0.9747 | 0.9737 | 0.9742 | 0.9891 | 0.9485 | +0.0013 | -0.0022 | 0.9030 | +0.0467 |
| sidewalk |  | 2.37 | 0.6604 | 0.8110 | 0.7806 | 0.7955 | 0.8340 | 0.6563 | +0.0042 | -0.0127 | 0.4973 | +0.1632 |
| building |  | 17.25 | 0.8553 | 0.9105 | 0.9337 | 0.9220 | 0.9696 | 0.8561 | -0.0008 | -0.0056 | 0.7649 | +0.0903 |
| wall | P2 | 0.41 | 0.3076 | 0.5508 | 0.4106 | 0.4705 | 0.4287 | 0.3347 | -0.0271 | -0.0715 | 0.1262 | +0.1814 |
| fence |  | 0.93 | 0.4772 | 0.6639 | 0.6292 | 0.6461 | 0.5837 | 0.4750 | +0.0022 | -0.0731 | 0.2810 | +0.1962 |
| pole |  | 1.12 | 0.4501 | 0.7134 | 0.5494 | 0.6207 | 0.6482 | 0.4444 | +0.0056 | -0.0226 | 0.3604 | +0.0897 |
| traffic light | P2 | 0.16 | 0.5130 | 0.7612 | 0.6114 | 0.6781 | 0.6989 | 0.5046 | +0.0084 | -0.0229 | 0.3770 | +0.1360 |
| traffic sign | P2 | 0.27 | 0.5010 | 0.8145 | 0.5655 | 0.6675 | 0.7017 | 0.4940 | +0.0069 | +0.0032 | 0.3600 | +0.1410 |
| vegetation |  | 17.87 | 0.8617 | 0.9129 | 0.9388 | 0.9257 | 0.9727 | 0.8622 | -0.0006 | -0.0047 | 0.8184 | +0.0433 |
| terrain |  | 1.06 | 0.5048 | 0.7086 | 0.6370 | 0.6709 | 0.7061 | 0.5032 | +0.0016 | -0.0232 | 0.3784 | +0.1264 |
| sky |  | 20.75 | 0.9530 | 0.9796 | 0.9723 | 0.9759 | 0.9942 | 0.9531 | -0.0002 | -0.0012 | 0.9047 | +0.0482 |
| person | P2 | 0.32 | 0.6232 | 0.8426 | 0.7054 | 0.7679 | 0.7969 | 0.6235 | -0.0003 | -0.0061 | 0.5621 | +0.0611 |
| rider | P1 | 0.01 | 0.4620 | 0.6728 | 0.5959 | 0.6320 | 0.6584 | 0.4532 | +0.0088 | +0.0154 | 0.3582 | +0.1037 |
| car |  | 10.51 | 0.8903 | 0.9293 | 0.9550 | 0.9420 | 0.9741 | 0.8919 | -0.0015 | -0.0035 | 0.8342 | +0.0562 |
| truck |  | 1.18 | 0.5254 | 0.7862 | 0.6130 | 0.6889 | 0.7017 | 0.5371 | -0.0117 | -0.0307 | 0.2368 | +0.2886 |
| bus |  | 0.73 | 0.8147 | 0.9021 | 0.8937 | 0.8979 | 0.9544 | 0.8331 | -0.0184 | -0.0081 | 0.2681 | +0.5466 |
| train | P1 | 0.01 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0005 | 0.0000 | +0.0000 | +0.0001 | 0.0000 | +0.0000 |
| motorcycle | P1 | 0.03 | 0.5645 | 0.7641 | 0.6837 | 0.7217 | 0.7650 | 0.5986 | -0.0341 | -0.0133 | 0.4601 | +0.1044 |
| bicycle | P1 | 0.02 | 0.5662 | 0.7367 | 0.7098 | 0.7230 | 0.7447 | 0.5569 | +0.0093 | -0.0052 | 0.3948 | +0.1714 |

Trung bình trên 8 class thiểu số:

| Run | mean IoU | mean AP |
|---|---|---|
| segformer_b1__zeroshot | 0.3298 | 0.4880 |
| segformer_b1__gpu_12g__PHU | 0.4457 | 0.6119 |
| segformer_b1__gpu_12g__PHUOH | 0.4422 | 0.5994 |

## 7. Top 10 cặp nhầm (test)

% = phần pixel GT của class bị dự đoán thành class kia.

| GT | Dự đoán | % pixel GT | % run trước |
|---|---|---|---|
| train | car | 70.96 | 71.13 |
| truck | car | 26.78 | 24.28 |
| wall | fence | 26.03 | 21.76 |
| traffic sign | building | 23.80 | 23.24 |
| pole | building | 21.51 | 21.26 |
| wall | building | 19.90 | 20.60 |
| traffic light | building | 19.87 | 19.17 |
| person | building | 18.58 | 18.46 |
| motorcycle | car | 18.29 | 14.11 |
| terrain | vegetation | 17.70 | 17.42 |

## 8. Lịch sử train (mỗi lần eval minival)

| iter | loss | lr | sec/iter | minival mIoU |  |
|---|---|---|---|---|---|
| 2000 | 1.175 | 5.838e-05 | 0.3582 | 0.5069 |  |
| 4000 | 1.20522 | 5.190e-05 | 0.3575 | 0.52251 |  |
| 6000 | 1.12611 | 4.541e-05 | 0.3612 | 0.52953 |  |
| 8000 | 1.09192 | 3.892e-05 | 0.3596 | 0.518 |  |
| 10000 | 1.08925 | 3.244e-05 | 0.3683 | 0.5308 |  |
| 12000 | 1.02172 | 2.595e-05 | 0.362 | 0.54044 |  |
| 14000 | 1.00149 | 1.946e-05 | 0.3601 | 0.54087 |  |
| 16000 | 0.98995 | 1.298e-05 | 0.3601 | 0.55021 |  |
| 18000 | 0.98097 | 6.490e-06 | 0.3595 | 0.5506 | best |
| 20000 | 0.9793 | 3.243e-09 | 0.3579 | 0.54663 |  |

## 9. Benchmark

`scripts/benchmark.py`: NVIDIA GeForce RTX 3060, bf16, batch 1, input 512×910 → output 720×1280, 100 lần đo.

| Mục | Không TTA | TTA (flip) |
|---|---|---|
| Latency mean (ms) | 19.63 | 37.31 |
| Latency p50 / p90 (ms) | 19.13 / 21.15 | 36.95 / 38.82 |
| FPS | 50.93 | 26.8 |
| Peak GPU memory (GB) | 0.4 | 0.4 |

| Mục | Giá trị |
|---|---|
| Tham số (M) | 13.68 |
| best.pt (MB) | 52.3 |
| Tổng iter | 20000 |
| sec/iter (đo đầu run) | 0.358 |
| Giờ train (từ train_log) | 2.02 |

## 10. Hình

**Ma trận dự đoán, chuẩn hoá theo hàng (recall %)**

![Ma trận dự đoán, chuẩn hoá theo hàng (recall %)](../../../results/segformer_b1__gpu_12g__PHUOH/vis/cm_test_recall.png)

**Ma trận dự đoán, chuẩn hoá theo cột (precision %)**

![Ma trận dự đoán, chuẩn hoá theo cột (precision %)](../../../results/segformer_b1__gpu_12g__PHUOH/vis/cm_test_precision.png)

**Chênh lệch ma trận recall so với `segformer_b1__gpu_12g__PHU` (xanh = tăng)**

![Chênh lệch ma trận recall so với `segformer_b1__gpu_12g__PHU` (xanh = tăng)](../../../results/segformer_b1__gpu_12g__PHUOH/vis/cm_test_diff_vs_prev.png)

**Đường precision–recall từng class (nét liền = run này, nét đứt = run trước)**

![Đường precision–recall từng class (nét liền = run này, nét đứt = run trước)](../../../results/segformer_b1__gpu_12g__PHUOH/vis/pr_curves_test.png)

**Đường train**

![Đường train](../../../results/segformer_b1__gpu_12g__PHUOH/vis/train_curve.png)

**Per-class IoU (test)**

![Per-class IoU (test)](../../../results/segformer_b1__gpu_12g__PHUOH/vis/per_class_iou.png)

<!-- MANUAL: phần dưới dòng này viết tay, script giữ nguyên khi chạy lại -->
## 11. Nhận xét

- Chỉ đổi loss so với run 1 (`segformer_b1__gpu_12g__PHU`): `ce` sang `ohem` (`ohem_thresh` 0.7, `ohem_min_kept` 100000; cách tính ở `pipeline.md`, nhật ký sai lệch). `base_short` 512 vì PHUHR thua trên minival. Mục đích: dồn gradient vào pixel khó (biên, vật nhỏ) mà không đổi dữ liệu.
- minival mIoU 0.5506 (+0.0009 so với 0.5497), checkpoint tốt nhất ở iter 18000 (iter 20000 chỉ 0.5466). Queue chọn `ohem`, BEST_B1 = PHUOH.
- +0.0009 nằm trong nhiễu. Phần thắng đến từ `train`: IoU 0.136 lên 0.157 (+0.0011 mIoU, chỉ 16 923 px GT). Bỏ `train` ra: 0.5725 so với 0.5727 (−0.0002). minival mAP giảm 0.6912 xuống 0.6842 (−0.0069).
- User đã xem các số này và quyết định giữ luật (minival, lớn hơn hẳn mới thắng), nên `ohem` được dùng cho PHULONG và B2.
- Test (chỉ để báo cáo): mIoU 0.6042 (−0.0024), TTA 0.6157 (−0.0002), mAP 0.7433 (−0.0152), pixel acc 0.9322 (không đổi).
- Per-class test IoU gần như đứng yên. Tăng nhẹ: `bicycle` +0.0093, `rider` +0.0088, `traffic light` +0.0084, `traffic sign` +0.0069, `pole` +0.0056. Giảm: `motorcycle` −0.0341, `wall` −0.0271, `bus` −0.0184, `truck` −0.0117. `train` vẫn 0.
- 8 class thiểu số: mean IoU 0.4457 xuống 0.4422, mean AP 0.6119 xuống 0.5994.
- Cơ chế: ngưỡng quyết định gần như giữ nguyên (mean precision 0.7576 lên 0.7597, mAcc 0.6974 xuống 0.6926), nhưng AP giảm mạnh ở `fence` (−0.0731), `wall` (−0.0715), `truck` (−0.0307), `terrain` (−0.0232), `traffic light` (−0.0229), `pole` (−0.0226). Nghi do OHEM bỏ loss ở pixel đã dễ (xác suất > 0.7): xác suất không còn được đẩy lên đều, thứ hạng xác suất giữa các ảnh kém đi dù argmax gần như không đổi.
- Nhầm lẫn tăng: `wall`→`fence` 21.76% lên 26.03%, `motorcycle`→`car` 14.11% lên 18.29%, `truck`→`car` 24.28% lên 26.78%.
- Flip TTA bù nhiều hơn: +0.0115 (run 1: +0.0093), nên TTA gần bằng run 1.
- Chi phí như run 1: 0.358 s/iter, 2.02 h. Suy luận 19.63 ms / 50.9 FPS; chênh với run 1 chỉ là nhiễu đo.

### Kết luận và việc tiếp theo

- Theo luật minival: chọn `ohem`, PHUOH là run trước của PHULONG và `segformer_b2__gpu_12g__PHU`.
- Trên test `ohem` ≈ `ce` (mIoU −0.0024, mAP −0.0152): chưa có bằng chứng `ohem` tốt hơn.
- Lớp `train` trên minival quá ít pixel, nên chênh dưới khoảng 0.007 mIoU giữa hai run không đáng tin. Đề xuất (chưa áp dụng): báo kèm minival mIoU bỏ `train` khi so hai run.
