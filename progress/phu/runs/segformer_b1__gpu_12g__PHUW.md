# segformer_b1__gpu_12g__PHUW

Sinh bởi `scripts/report_run.py` ngày 2026-12-05. Split cho bảng per-class / ma trận: `test`. Baseline: `segformer_b1__zeroshot`. Run trước: `segformer_b1__gpu_12g__PHU`.

## 1. Định danh

| Mục | Giá trị |
|---|---|
| Run | `segformer_b1__gpu_12g__PHUW` |
| Owner | PHUW |
| Ngày train xong | 2026-12-05 |
| Commit code | `abf4fd7` |
| GPU | NVIDIA GeForce RTX 3060 |
| Python | 3.12.10 (Windows) |
| torch | 2.14.1+cu130 cuda 13.0 cudnn 92400 |
| transformers | 5.24.1 |

## 2. Cấu hình

| Key | Giá trị |
|---|---|
| `run_name` | `segformer_b1__gpu_12g__PHUW` |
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
| `model.loss` | `ce_weighted` |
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
| `train.sec_per_iter` | `0.3585` |

## 3. Thay đổi so với run trước

| Key | segformer_b1__gpu_12g__PHU | segformer_b1__gpu_12g__PHUW |
|---|---|---|
| `model.loss` | `ce` | `ce_weighted` |
| `train.sec_per_iter` | `0.3612` | `0.3585` |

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
| minival | 0.5235 | 0.6792 | 0.8906 | 0.6925 | 0.6446 | 0.6595 | +0.1136 | -0.0262 | -0.0120 |
| test | 0.5861 | 0.7569 | 0.9196 | 0.7583 | 0.6716 | 0.7085 | +0.1184 | -0.0206 | -0.0016 |
| test_tta | 0.5972 | 0.7706 | 0.9235 | 0.7653 | 0.6831 | 0.7180 | +0.1295 | -0.0187 | -0.0014 |

## 6. Per-class (test)

Thiểu số: P1/P2 theo README §0.4. % pixel = tỉ lệ pixel GT của class trên split này (bỏ 255).

| Class | Thiểu số | % pixel | IoU | Precision | Recall | F1 | AP | IoU run trước | Δ IoU | Δ AP | IoU baseline | Δ IoU vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| road |  | 25.02 | 0.9315 | 0.9842 | 0.9457 | 0.9645 | 0.9913 | 0.9485 | -0.0169 | +0.0000 | 0.9030 | +0.0285 |
| sidewalk |  | 2.37 | 0.6094 | 0.7020 | 0.8221 | 0.7573 | 0.8311 | 0.6563 | -0.0468 | -0.0157 | 0.4973 | +0.1121 |
| building |  | 17.25 | 0.8385 | 0.9287 | 0.8963 | 0.9122 | 0.9713 | 0.8561 | -0.0175 | -0.0039 | 0.7649 | +0.0736 |
| wall | P2 | 0.41 | 0.3558 | 0.4989 | 0.5536 | 0.5248 | 0.5189 | 0.3347 | +0.0211 | +0.0187 | 0.1262 | +0.2295 |
| fence |  | 0.93 | 0.4499 | 0.5472 | 0.7165 | 0.6206 | 0.6946 | 0.4750 | -0.0251 | +0.0378 | 0.2810 | +0.1688 |
| pole |  | 1.12 | 0.4119 | 0.4814 | 0.7405 | 0.5835 | 0.6604 | 0.4444 | -0.0325 | -0.0104 | 0.3604 | +0.0516 |
| traffic light | P2 | 0.16 | 0.4666 | 0.5330 | 0.7892 | 0.6363 | 0.7286 | 0.5046 | -0.0380 | +0.0067 | 0.3770 | +0.0896 |
| traffic sign | P2 | 0.27 | 0.4560 | 0.5581 | 0.7137 | 0.6264 | 0.7056 | 0.4940 | -0.0380 | +0.0071 | 0.3600 | +0.0960 |
| vegetation |  | 17.87 | 0.8505 | 0.9268 | 0.9117 | 0.9192 | 0.9756 | 0.8622 | -0.0117 | -0.0018 | 0.8184 | +0.0321 |
| terrain |  | 1.06 | 0.4771 | 0.5534 | 0.7758 | 0.6460 | 0.7155 | 0.5032 | -0.0261 | -0.0138 | 0.3784 | +0.0987 |
| sky |  | 20.75 | 0.9476 | 0.9836 | 0.9628 | 0.9731 | 0.9953 | 0.9531 | -0.0056 | -0.0001 | 0.9047 | +0.0428 |
| person | P2 | 0.32 | 0.5857 | 0.6873 | 0.7985 | 0.7387 | 0.8024 | 0.6235 | -0.0378 | -0.0007 | 0.5621 | +0.0236 |
| rider | P1 | 0.01 | 0.4620 | 0.6398 | 0.6245 | 0.6320 | 0.6607 | 0.4532 | +0.0089 | +0.0178 | 0.3582 | +0.1038 |
| car |  | 10.51 | 0.8843 | 0.9306 | 0.9467 | 0.9386 | 0.9754 | 0.8919 | -0.0075 | -0.0022 | 0.8342 | +0.0502 |
| truck |  | 1.18 | 0.5402 | 0.6656 | 0.7414 | 0.7015 | 0.7288 | 0.5371 | +0.0031 | -0.0036 | 0.2368 | +0.3034 |
| bus |  | 0.73 | 0.7741 | 0.8557 | 0.8904 | 0.8727 | 0.9381 | 0.8331 | -0.0590 | -0.0244 | 0.2681 | +0.5060 |
| train | P1 | 0.01 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0005 | 0.0000 | +0.0000 | +0.0001 | 0.0000 | +0.0000 |
| motorcycle | P1 | 0.03 | 0.5578 | 0.6647 | 0.7763 | 0.7162 | 0.7526 | 0.5986 | -0.0407 | -0.0257 | 0.4601 | +0.0977 |
| bicycle | P1 | 0.02 | 0.5364 | 0.6188 | 0.8012 | 0.6983 | 0.7339 | 0.5569 | -0.0205 | -0.0161 | 0.3948 | +0.1416 |

Trung bình trên 8 class thiểu số:

| Run | mean IoU | mean AP |
|---|---|---|
| segformer_b1__zeroshot | 0.3298 | 0.4880 |
| segformer_b1__gpu_12g__PHU | 0.4457 | 0.6119 |
| segformer_b1__gpu_12g__PHUW | 0.4275 | 0.6129 |

## 7. Top 10 cặp nhầm (test)

% = phần pixel GT của class bị dự đoán thành class kia.

| GT | Dự đoán | % pixel GT | % run trước |
|---|---|---|---|
| train | car | 70.75 | 71.13 |
| wall | fence | 20.57 | 21.76 |
| truck | car | 16.66 | 24.28 |
| rider | person | 14.77 | 10.77 |
| person | building | 12.77 | 18.46 |
| wall | building | 12.44 | 20.60 |
| motorcycle | car | 10.73 | 14.11 |
| pole | building | 10.64 | 21.26 |
| traffic sign | building | 10.50 | 23.24 |
| terrain | sidewalk | 9.49 | 8.40 |

## 8. Lịch sử train (mỗi lần eval minival)

| iter | loss | lr | sec/iter | minival mIoU |  |
|---|---|---|---|---|---|
| 2000 | 0.635 | 5.838e-05 | 0.3588 | 0.47611 |  |
| 4000 | 0.66305 | 5.190e-05 | 0.3539 | 0.49236 |  |
| 6000 | 0.56681 | 4.541e-05 | 0.3399 | 0.49958 |  |
| 8000 | 0.50671 | 3.892e-05 | 0.3398 | 0.48525 |  |
| 10000 | 0.47138 | 3.244e-05 | 0.3412 | 0.49743 |  |
| 12000 | 0.42814 | 2.595e-05 | 0.3396 | 0.51416 |  |
| 14000 | 0.42617 | 1.946e-05 | 0.3399 | 0.49688 |  |
| 16000 | 0.37671 | 1.298e-05 | 0.3463 | 0.513 |  |
| 18000 | 0.36424 | 6.490e-06 | 0.3422 | 0.51351 |  |
| 20000 | 0.34255 | 3.243e-09 | 0.3449 | 0.52353 | best |

## 9. Benchmark

`scripts/benchmark.py`: NVIDIA GeForce RTX 3060, bf16, batch 1, input 512×910 → output 720×1280, 100 lần đo.

| Mục | Không TTA | TTA (flip) |
|---|---|---|
| Latency mean (ms) | 22.63 | 39.07 |
| Latency p50 / p90 (ms) | 22.05 / 25.26 | 38.44 / 41.12 |
| FPS | 44.18 | 25.6 |
| Peak GPU memory (GB) | 0.4 | 0.4 |

| Mục | Giá trị |
|---|---|
| Tham số (M) | 13.68 |
| best.pt (MB) | 52.3 |
| Tổng iter | 20000 |
| sec/iter (đo đầu run) | 0.3585 |
| Giờ train (từ train_log) | 1.94 |

## 10. Hình

**Ma trận dự đoán, chuẩn hoá theo hàng (recall %)**

![Ma trận dự đoán, chuẩn hoá theo hàng (recall %)](../../../results/segformer_b1__gpu_12g__PHUW/vis/cm_test_recall.png)

**Ma trận dự đoán, chuẩn hoá theo cột (precision %)**

![Ma trận dự đoán, chuẩn hoá theo cột (precision %)](../../../results/segformer_b1__gpu_12g__PHUW/vis/cm_test_precision.png)

**Chênh lệch ma trận recall so với `segformer_b1__gpu_12g__PHU` (xanh = tăng)**

![Chênh lệch ma trận recall so với `segformer_b1__gpu_12g__PHU` (xanh = tăng)](../../../results/segformer_b1__gpu_12g__PHUW/vis/cm_test_diff_vs_prev.png)

**Đường precision–recall từng class (nét liền = run này, nét đứt = run trước)**

![Đường precision–recall từng class (nét liền = run này, nét đứt = run trước)](../../../results/segformer_b1__gpu_12g__PHUW/vis/pr_curves_test.png)

**Đường train**

![Đường train](../../../results/segformer_b1__gpu_12g__PHUW/vis/train_curve.png)

**Per-class IoU (test)**

![Per-class IoU (test)](../../../results/segformer_b1__gpu_12g__PHUW/vis/per_class_iou.png)

<!-- MANUAL: phần dưới dòng này viết tay, script giữ nguyên khi chạy lại -->
## 11. Nhận xét

- Chỉ đổi một thứ so với run 1: `model.loss` `ce` sang `ce_weighted` (trọng số trong `results/data_stats/class_weights.json`, class thiểu số khoảng 1.6, `road` 0.13).
- Kết quả **kém hơn** run 1 trên mọi chỉ số tổng: test mIoU 0.5861 (−0.0206), mAP 0.7569 (−0.0016), pixel acc 0.9196 (−0.0127).
- Trung bình 8 class thiểu số: IoU giảm 0.4457 xuống 0.4275, AP gần như giữ nguyên (0.6119 lên 0.6129). Chỉ `wall` (+0.0211), `rider` (+0.0089), `truck` (+0.0031) tăng IoU.
- Cơ chế: recall tăng (mAcc 0.6974 lên 0.7583), precision giảm mạnh hơn (mean precision 0.7576 xuống 0.6716). Ví dụ `pole`: recall 0.5415 lên 0.7405, precision 0.7126 xuống 0.4814.
- Ma trận chênh lệch: các lỗi "vật nhỏ thành `building`" giảm khoảng một nửa (`traffic sign` 23.24% xuống 10.50%, `pole` 21.26% xuống 10.64%), nhưng các class này lại bị đoán thừa sang vùng của class khác.
- AP gần như không đổi trong khi IoU giảm: trọng số chủ yếu dời ngưỡng quyết định chứ không làm model phân biệt tốt hơn.
- `train` vẫn IoU = 0 (70.75% pixel thành `car`): trọng số loss không bù được việc gần như không có dữ liệu.

### Kết luận và việc tiếp theo

- Giữ `ce` làm mặc định. Run tốt nhất của PHU vẫn là `segformer_b1__gpu_12g__PHU`.
- Muốn cải thiện class thiểu số cần thêm dữ liệu thật (lô của Thư, README §0.4), hoặc thử cách khác: OHEM, rare-class sampling, train dài hơn.
