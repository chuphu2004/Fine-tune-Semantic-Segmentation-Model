# segman_s__colab_t4__NAM

Sinh bởi `scripts/report_run.py` ngày 2026-12-06. Split cho bảng per-class / ma trận: `test`. Baseline: `segman_s__zeroshot__NAM`. Run trước: `—`.

## 1. Định danh

| Mục | Giá trị |
|---|---|
| Run | `segman_s__colab_t4__NAM` |
| Owner | NAM |
| Ngày train xong | 2026-12-06 |
| Commit code | `7f16f9e39119789af496110f1a0e1cb730f9b6c7` |
| GPU | Tesla T4 |
| Python | 3.11.18 (Linux) |
| torch | 2.6.0+cu126 cuda 12.6 cudnn 90501 |
| transformers | 5.14.1 |

## 2. Cấu hình

| Key | Giá trị |
|---|---|
| `run_name` | `segman_s__colab_t4__NAM` |
| `model_key` | `segman_s` |
| `seed` | `42` |
| `model.arch` | `segman` |
| `model.init` | `cityscapes` |
| `model.init_checkpoint` | `checkpoints/pretrained/segman_s_cityscapes.pth` |
| `model.optimizer` | `adamw` |
| `model.lr` | `6e-05` |
| `model.weight_decay` | `0.01` |
| `model.backbone_lr_mult` | `1.0` |
| `model.head_lr_mult` | `10.0` |
| `model.loss` | `ce` |
| `model.grad_clip` | `None` |
| `model.warmup_iters` | `1500` |
| `model.mean` | `[0.485, 0.456, 0.406]` |
| `model.std` | `[0.229, 0.224, 0.225]` |
| `model.size_divisor` | `32` |
| `hw.name` | `colab_t4` |
| `hw.precision` | `fp16` |
| `hw.base_short` | `512` |
| `hw.eval_short` | `512` |
| `hw.crop_size` | `[512, 512]` |
| `hw.batch_size` | `2` |
| `hw.accum` | `4` |
| `hw.num_workers` | `2` |
| `hw.time_budget_hours` | `6` |
| `hw.max_iters` | `20000` |
| `hw.eval_interval` | `2000` |
| `hw.ckpt_root` | `/content/drive/MyDrive/M33/checkpoints` |
| `train.total_iters` | `10500` |
| `train.sec_per_iter` | `1.715` |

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
| minival | 0.5734 | 0.7141 | 0.9116 | 0.6681 | 0.7493 | 0.6961 | +0.0797 | N/A | N/A |
| test | 0.6425 | 0.8006 | 0.9400 | 0.7336 | 0.7782 | 0.7532 | +0.0811 | N/A | N/A |

## 6. Per-class (test)

Thiểu số: P1/P2 theo README §0.4. % pixel = tỉ lệ pixel GT của class trên split này (bỏ 255).

| Class | Thiểu số | % pixel | IoU | Precision | Recall | F1 | AP | IoU run trước | Δ IoU | Δ AP | IoU baseline | Δ IoU vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| road |  | 25.02 | 0.9539 | 0.9749 | 0.9780 | 0.9764 | 0.9935 | N/A | N/A | N/A | 0.9362 | +0.0177 |
| sidewalk |  | 2.37 | 0.6902 | 0.8464 | 0.7891 | 0.8167 | 0.8822 | N/A | N/A | N/A | 0.6143 | +0.0760 |
| building |  | 17.25 | 0.8695 | 0.9199 | 0.9407 | 0.9302 | 0.9795 | N/A | N/A | N/A | 0.8350 | +0.0345 |
| wall | P2 | 0.41 | 0.3469 | 0.5485 | 0.4857 | 0.5152 | 0.5728 | N/A | N/A | N/A | 0.2200 | +0.1270 |
| fence |  | 0.93 | 0.5224 | 0.6794 | 0.6934 | 0.6863 | 0.7511 | N/A | N/A | N/A | 0.4125 | +0.1100 |
| pole |  | 1.12 | 0.5038 | 0.7541 | 0.6029 | 0.6700 | 0.7442 | N/A | N/A | N/A | 0.4579 | +0.0459 |
| traffic light | P2 | 0.16 | 0.5499 | 0.7917 | 0.6429 | 0.7096 | 0.7704 | N/A | N/A | N/A | 0.4669 | +0.0830 |
| traffic sign | P2 | 0.27 | 0.5624 | 0.7866 | 0.6637 | 0.7199 | 0.7695 | N/A | N/A | N/A | 0.4757 | +0.0867 |
| vegetation |  | 17.87 | 0.8759 | 0.9268 | 0.9410 | 0.9338 | 0.9810 | N/A | N/A | N/A | 0.8363 | +0.0396 |
| terrain |  | 1.06 | 0.5245 | 0.6928 | 0.6835 | 0.6881 | 0.7273 | N/A | N/A | N/A | 0.4480 | +0.0766 |
| sky |  | 20.75 | 0.9557 | 0.9781 | 0.9766 | 0.9773 | 0.9954 | N/A | N/A | N/A | 0.9261 | +0.0296 |
| person | P2 | 0.32 | 0.6907 | 0.8770 | 0.7648 | 0.8171 | 0.8449 | N/A | N/A | N/A | 0.6403 | +0.0504 |
| rider | P1 | 0.01 | 0.5508 | 0.7961 | 0.6412 | 0.7103 | 0.7740 | N/A | N/A | N/A | 0.4986 | +0.0522 |
| car |  | 10.51 | 0.9117 | 0.9552 | 0.9524 | 0.9538 | 0.9873 | N/A | N/A | N/A | 0.8671 | +0.0446 |
| truck |  | 1.18 | 0.6488 | 0.8300 | 0.7482 | 0.7870 | 0.8368 | N/A | N/A | N/A | 0.4456 | +0.2032 |
| bus |  | 0.73 | 0.8531 | 0.9249 | 0.9166 | 0.9208 | 0.9688 | N/A | N/A | N/A | 0.4979 | +0.3552 |
| train | P1 | 0.01 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0043 | N/A | N/A | N/A | 0.0056 | -0.0056 |
| motorcycle | P1 | 0.03 | 0.6141 | 0.8325 | 0.7006 | 0.7609 | 0.8259 | N/A | N/A | N/A | 0.6290 | -0.0150 |
| bicycle | P1 | 0.02 | 0.5836 | 0.6714 | 0.8170 | 0.7371 | 0.8020 | N/A | N/A | N/A | 0.4551 | +0.1285 |

Trung bình trên 8 class thiểu số:

| Run | mean IoU | mean AP |
|---|---|---|
| segman_s__zeroshot__NAM | 0.4239 | 0.5982 |
| segman_s__colab_t4__NAM | 0.4873 | 0.6705 |

## 7. Top 10 cặp nhầm (test)

% = phần pixel GT của class bị dự đoán thành class kia.

| GT | Dự đoán | % pixel GT | % run trước |
|---|---|---|---|
| train | car | 71.75 | N/A |
| wall | fence | 22.34 | N/A |
| wall | building | 20.23 | N/A |
| pole | building | 17.53 | N/A |
| traffic sign | building | 17.25 | N/A |
| traffic light | building | 16.11 | N/A |
| person | building | 16.02 | N/A |
| truck | car | 15.24 | N/A |
| terrain | vegetation | 13.64 | N/A |
| sidewalk | road | 12.48 | N/A |

## 8. Lịch sử train (mỗi lần eval minival)

| iter | loss | lr | sec/iter | minival mIoU |  |
|---|---|---|---|---|---|
| 2000 | 0.41729 | 5.667e-05 | 1.7101 | 0.55458 |  |
| 4000 | 0.31618 | 4.334e-05 | 1.7105 | 0.55921 |  |
| 6000 | 0.28764 | 3.001e-05 | 1.6726 | 0.57016 |  |
| 8000 | 0.30483 | 1.667e-05 | 1.6881 | 0.57337 | best |
| 10000 | 0.27226 | 3.340e-06 | 1.6777 | 0.57254 |  |
| 10500 | 0.27523 | 6.667e-09 | 1.7094 | 0.56859 |  |

## 9. Benchmark

`scripts/benchmark.py`: Tesla T4, fp16, batch 1, input 512×910 → output 720×1280, 100 lần đo.

| Mục | Không TTA | TTA (flip) |
|---|---|---|
| Latency mean (ms) | 83.68 | 170.36 |
| Latency p50 / p90 (ms) | 79.83 / 95.87 | 163.96 / 191.93 |
| FPS | 11.95 | 5.87 |
| Peak GPU memory (GB) | 0.33 | 0.4 |

| Mục | Giá trị |
|---|---|
| Tham số (M) | 29.41 |
| best.pt (MB) | 112.5 |
| Tổng iter | 10500 |
| sec/iter (đo đầu run) | 1.715 |
| Giờ train (từ train_log) | 4.95 |

## 10. Hình

**Ma trận dự đoán, chuẩn hoá theo hàng (recall %)**

![Ma trận dự đoán, chuẩn hoá theo hàng (recall %)](../../../results/segman_s__colab_t4__NAM/vis/cm_test_recall.png)

**Ma trận dự đoán, chuẩn hoá theo cột (precision %)**

![Ma trận dự đoán, chuẩn hoá theo cột (precision %)](../../../results/segman_s__colab_t4__NAM/vis/cm_test_precision.png)

**Đường precision–recall từng class (nét liền = run này, nét đứt = run trước)**

![Đường precision–recall từng class (nét liền = run này, nét đứt = run trước)](../../../results/segman_s__colab_t4__NAM/vis/pr_curves_test.png)

**Đường train**

![Đường train](../../../results/segman_s__colab_t4__NAM/vis/train_curve.png)

**Per-class IoU (test)**

![Per-class IoU (test)](../../../results/segman_s__colab_t4__NAM/vis/per_class_iou.png)

<!-- MANUAL: phần dưới dòng này viết tay, script giữ nguyên khi chạy lại -->
## 11. Nhận xét

- SegMAN-S hoàn thành 10.500 bước. `last.pt` ghi 17.804,04 giây train (4 giờ 56 phút 44 giây), chưa tính thời gian đánh giá và lưu checkpoint. Phép đo đầu run dùng để tính ngân sách là 1,715 giây/bước cập nhật.
- Trên 500 ảnh minival, mIoU tăng từ 49,37% lên 57,34%. Pixel mAP tăng từ 61,24% lên 71,41%. Lớp `bus` tăng mạnh nhất về IoU, từ 32,72% lên 68,45%. Lớp `train` giảm từ 1,82% xuống 0%.
- `best.pt` ở bước 8.000 đạt mIoU minival 57,34%. `last.pt` ở bước 10.500 đạt 56,86% minival tại lần đánh giá cuối của train. Dùng `best.pt` cho đánh giá cuối và `last.pt` để resume.
- Hai checkpoint lưu ở `MyDrive/M33/checkpoints/segman_s__colab_t4__NAM/` và đã được đối chiếu với bản tải về. [Thông tin xuất từ Colab](segman_s__colab_t4__NAM_colab_export.json).
- Trên 1.000 ảnh test, mIoU tăng từ 56,15% lên 64,25% (+8,11 điểm phần trăm tính từ số liệu đầy đủ). Pixel mAP tăng từ 71,17% lên 80,06%.
- Độ trễ trung bình không TTA là 84,16 ms/ảnh (zero-shot) và 83,68 ms/ảnh (v1) trên cùng Tesla T4, FP16, batch 1, ảnh đầu vào 512×910. Lượt benchmark cũng đo flip TTA, 167,82 và 170,36 ms/ảnh. mIoU test được đo với TTA tắt cho cả hai model.
- [24 ảnh so sánh](../../../results/segman_s__colab_t4__NAM/compare/), [benchmark zero-shot](../../../results/segman_s__zeroshot__NAM/benchmark.json), [benchmark v1](../../../results/segman_s__colab_t4__NAM/benchmark.json) và [log Colab](https://colab.research.google.com/drive/16kIAo53kdoK-G24Yg0G6WdqygnMaGPDF?hl=vi#scrollTo=m33-10).

| Checkpoint | Bước | Byte | SHA-256 |
|---|---:|---:|---|
| `best.pt` | 8.000 | 117.944.036 | `6ce07c19aea321530dd068115454170e266bd064ab4f70706ee7c84920579381` |
| `last.pt` | 10.500 | 353.722.575 | `4ad69bf30a86cbff3141ef4465604de64d575870824d1f7540fd80011c1d775e` |
