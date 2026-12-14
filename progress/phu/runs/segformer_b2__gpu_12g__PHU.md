# segformer_b2__gpu_12g__PHU

Sinh bởi `scripts/report_run.py` ngày 2026-12-06. Split cho bảng per-class / ma trận: `test`. Baseline: `segformer_b1__zeroshot`. Run trước: `segformer_b1__gpu_12g__PHUOH`.

## 1. Định danh

| Mục | Giá trị |
|---|---|
| Run | `segformer_b2__gpu_12g__PHU` |
| Owner | PHU |
| Ngày train xong | 2026-12-06 |
| Commit code | `09d6200-dirty` |
| GPU | NVIDIA GeForce RTX 3060 |
| Python | 3.12.10 (Windows) |
| torch | 2.14.1+cu130 cuda 13.0 cudnn 92400 |
| transformers | 5.24.1 |

## 2. Cấu hình

| Key | Giá trị |
|---|---|
| `run_name` | `segformer_b2__gpu_12g__PHU` |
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
| `train.sec_per_iter` | `0.8002` |

## 3. Thay đổi so với run trước

| Key | segformer_b1__gpu_12g__PHUOH | segformer_b2__gpu_12g__PHU |
|---|---|---|
| `model.hf_id` | `nvidia/segformer-b1-finetuned-cityscapes-1024-1024` | `nvidia/segformer-b2-finetuned-cityscapes-1024-1024` |
| `model_key` | `segformer_b1` | `segformer_b2` |
| `train.sec_per_iter` | `0.358` | `0.8002` |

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
| minival | 0.5692 | 0.6910 | 0.9121 | 0.6555 | 0.7510 | 0.6925 | +0.1593 | +0.0186 | +0.0068 |
| test | 0.6327 | 0.7799 | 0.9377 | 0.7245 | 0.7742 | 0.7472 | +0.1650 | +0.0285 | +0.0367 |
| test_tta | 0.6410 | 0.7873 | 0.9402 | 0.7275 | 0.7838 | 0.7532 | +0.1733 | +0.0253 | +0.0239 |

## 6. Per-class (test)

Thiểu số: P1/P2 theo README §0.4. % pixel = tỉ lệ pixel GT của class trên split này (bỏ 255).

| Class | Thiểu số | % pixel | IoU | Precision | Recall | F1 | AP | IoU run trước | Δ IoU | Δ AP | IoU baseline | Δ IoU vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| road |  | 25.02 | 0.9532 | 0.9770 | 0.9751 | 0.9760 | 0.9921 | 0.9497 | +0.0035 | +0.0030 | 0.9030 | +0.0502 |
| sidewalk |  | 2.37 | 0.6791 | 0.8333 | 0.7859 | 0.8089 | 0.8363 | 0.6604 | +0.0187 | +0.0024 | 0.4973 | +0.1819 |
| building |  | 17.25 | 0.8678 | 0.9218 | 0.9368 | 0.9292 | 0.9739 | 0.8553 | +0.0126 | +0.0043 | 0.7649 | +0.1029 |
| wall | P2 | 0.41 | 0.4444 | 0.6431 | 0.5898 | 0.6153 | 0.6321 | 0.3076 | +0.1367 | +0.2034 | 0.1262 | +0.3181 |
| fence |  | 0.93 | 0.5379 | 0.7294 | 0.6720 | 0.6995 | 0.7555 | 0.4772 | +0.0607 | +0.1718 | 0.2810 | +0.2569 |
| pole |  | 1.12 | 0.4894 | 0.7192 | 0.6050 | 0.6571 | 0.7042 | 0.4501 | +0.0393 | +0.0560 | 0.3604 | +0.1290 |
| traffic light | P2 | 0.16 | 0.5583 | 0.7556 | 0.6814 | 0.7166 | 0.7586 | 0.5130 | +0.0453 | +0.0597 | 0.3770 | +0.1813 |
| traffic sign | P2 | 0.27 | 0.5580 | 0.8017 | 0.6473 | 0.7163 | 0.7400 | 0.5010 | +0.0570 | +0.0383 | 0.3600 | +0.1980 |
| vegetation |  | 17.87 | 0.8693 | 0.9194 | 0.9409 | 0.9301 | 0.9752 | 0.8617 | +0.0076 | +0.0025 | 0.8184 | +0.0509 |
| terrain |  | 1.06 | 0.5130 | 0.6876 | 0.6689 | 0.6781 | 0.6968 | 0.5048 | +0.0082 | -0.0092 | 0.3784 | +0.1346 |
| sky |  | 20.75 | 0.9553 | 0.9793 | 0.9750 | 0.9771 | 0.9953 | 0.9530 | +0.0023 | +0.0012 | 0.9047 | +0.0505 |
| person | P2 | 0.32 | 0.6532 | 0.8656 | 0.7269 | 0.7902 | 0.8133 | 0.6232 | +0.0300 | +0.0164 | 0.5621 | +0.0911 |
| rider | P1 | 0.01 | 0.5105 | 0.7452 | 0.6184 | 0.6759 | 0.7329 | 0.4620 | +0.0485 | +0.0745 | 0.3582 | +0.1522 |
| car |  | 10.51 | 0.9031 | 0.9409 | 0.9575 | 0.9491 | 0.9769 | 0.8903 | +0.0128 | +0.0028 | 0.8342 | +0.0690 |
| truck |  | 1.18 | 0.5695 | 0.7618 | 0.6929 | 0.7257 | 0.7339 | 0.5254 | +0.0441 | +0.0323 | 0.2368 | +0.3327 |
| bus |  | 0.73 | 0.8289 | 0.9440 | 0.8718 | 0.9065 | 0.9633 | 0.8147 | +0.0142 | +0.0089 | 0.2681 | +0.5608 |
| train | P1 | 0.01 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0002 | 0.0000 | +0.0000 | -0.0003 | 0.0000 | +0.0000 |
| motorcycle | P1 | 0.03 | 0.5667 | 0.7987 | 0.6612 | 0.7235 | 0.7803 | 0.5645 | +0.0022 | +0.0152 | 0.4601 | +0.1066 |
| bicycle | P1 | 0.02 | 0.5635 | 0.6867 | 0.7584 | 0.7208 | 0.7580 | 0.5662 | -0.0027 | +0.0133 | 0.3948 | +0.1687 |

Trung bình trên 8 class thiểu số:

| Run | mean IoU | mean AP |
|---|---|---|
| segformer_b1__zeroshot | 0.3298 | 0.4880 |
| segformer_b1__gpu_12g__PHUOH | 0.4422 | 0.5994 |
| segformer_b2__gpu_12g__PHU | 0.4818 | 0.6519 |

## 7. Top 10 cặp nhầm (test)

% = phần pixel GT của class bị dự đoán thành class kia.

| GT | Dự đoán | % pixel GT | % run trước |
|---|---|---|---|
| train | car | 70.85 | 70.96 |
| truck | car | 21.10 | 26.78 |
| person | building | 18.36 | 18.58 |
| motorcycle | car | 17.91 | 18.29 |
| pole | building | 17.72 | 21.51 |
| wall | building | 17.18 | 19.90 |
| traffic sign | building | 17.16 | 23.80 |
| terrain | vegetation | 16.20 | 17.70 |
| traffic light | building | 15.06 | 19.87 |
| sidewalk | road | 12.51 | 13.50 |

## 8. Lịch sử train (mỗi lần eval minival)

| iter | loss | lr | sec/iter | minival mIoU |  |
|---|---|---|---|---|---|
| 2000 | 1.15105 | 5.838e-05 | 0.7647 | 0.53682 |  |
| 4000 | 1.18622 | 5.190e-05 | 0.7638 | 0.55836 |  |
| 6000 | 1.11295 | 4.541e-05 | 0.7938 | 0.54759 |  |
| 8000 | 1.06934 | 3.892e-05 | 0.799 | 0.55262 |  |
| 10000 | 1.01125 | 3.244e-05 | 0.7965 | 0.55609 |  |
| 12000 | 0.99216 | 2.595e-05 | 0.7961 | 0.56341 |  |
| 14000 | 0.96356 | 1.946e-05 | 0.8112 | 0.56213 |  |
| 16000 | 0.95738 | 1.298e-05 | 1.1324 | 0.56678 |  |
| 18000 | 0.92658 | 6.490e-06 | 0.7657 | 0.56444 |  |
| 20000 | 0.93064 | 3.243e-09 | 0.7766 | 0.5692 | best |

## 9. Benchmark

`scripts/benchmark.py`: NVIDIA GeForce RTX 3060, bf16, batch 1, input 512×910 → output 720×1280, 100 lần đo.

| Mục | Không TTA | TTA (flip) |
|---|---|---|
| Latency mean (ms) | 54.78 | 87.59 |
| Latency p50 / p90 (ms) | 54.31 / 68.88 | 85.39 / 95.49 |
| FPS | 18.25 | 11.42 |
| Peak GPU memory (GB) | 1.06 | 1.07 |

| Mục | Giá trị |
|---|---|
| Tham số (M) | 27.36 |
| best.pt (MB) | 104.5 |
| Tổng iter | 20000 |
| sec/iter (đo đầu run) | 0.8002 |
| Giờ train (từ train_log) | 4.53 |

## 10. Hình

**Ma trận dự đoán, chuẩn hoá theo hàng (recall %)**

![Ma trận dự đoán, chuẩn hoá theo hàng (recall %)](../../../results/segformer_b2__gpu_12g__PHU/vis/cm_test_recall.png)

**Ma trận dự đoán, chuẩn hoá theo cột (precision %)**

![Ma trận dự đoán, chuẩn hoá theo cột (precision %)](../../../results/segformer_b2__gpu_12g__PHU/vis/cm_test_precision.png)

**Chênh lệch ma trận recall so với `segformer_b1__gpu_12g__PHUOH` (xanh = tăng)**

![Chênh lệch ma trận recall so với `segformer_b1__gpu_12g__PHUOH` (xanh = tăng)](../../../results/segformer_b2__gpu_12g__PHU/vis/cm_test_diff_vs_prev.png)

**Đường precision–recall từng class (nét liền = run này, nét đứt = run trước)**

![Đường precision–recall từng class (nét liền = run này, nét đứt = run trước)](../../../results/segformer_b2__gpu_12g__PHU/vis/pr_curves_test.png)

**Đường train**

![Đường train](../../../results/segformer_b2__gpu_12g__PHU/vis/train_curve.png)

**Per-class IoU (test)**

![Per-class IoU (test)](../../../results/segformer_b2__gpu_12g__PHU/vis/per_class_iou.png)

<!-- MANUAL: phần dưới dòng này viết tay, script giữ nguyên khi chạy lại -->
## 11. Nhận xét

- Đổi model so với PHUOH: SegFormer-B1 sang B2 (`nvidia/segformer-b2-finetuned-cityscapes-1024-1024`, 13.68M lên 27.36M tham số). Giữ loss `ohem`, `base_short` 512, 20000 iter, batch 4×2, crop 512×1024. Lý do: B1 chững ở minival ~0.55 dù đã đổi loss, độ phân giải và số iter.
- minival mIoU 0.5692: +0.0186 so với PHUOH, +0.0195 so với PHU, cao nhất trong mọi run. Checkpoint tốt nhất ở iter 20000 (cuối run), đường minival còn tăng (0.5668 ở iter 16000).
- Thắng không nhờ `train` (IoU minival 0.000): bỏ `train` ra vẫn 0.6008 so với 0.5725 của PHUOH (+0.0283). Queue kết thúc sau run này, không có dòng DECISION; theo luật minival đây là run tốt nhất.
- Test (chỉ để báo cáo), so với PHUOH / PHU: mIoU 0.6327 (+0.0285 / +0.0260), TTA 0.6410 (+0.0253 / +0.0251), mAP 0.7799 (+0.0367 / +0.0215), pixel acc 0.9377 (+0.0055 / +0.0054).
- Zero-shot B2 (`segformer_b2__zeroshot`, notebook tự eval): test 0.5048, minival 0.4403. Fine-tune thêm +0.1279 test so với zero-shot của chính nó (B1: +0.1389). Δ so với baseline chung (B1 zero-shot 0.4677): +0.1650.
- Lớp yếu tăng rõ (test IoU, so với PHUOH / PHU): `wall` +0.1367 / +0.1097, `traffic sign` +0.0570 / +0.0639, `fence` +0.0607 / +0.0629, `rider` +0.0485 / +0.0573, `traffic light` +0.0453 / +0.0537, `pole` +0.0393 / +0.0449, `truck` +0.0441 / +0.0324, `person` +0.0300 / +0.0297.
- Đứng yên: `terrain` +0.0082 / +0.0098, `bicycle` −0.0027 / +0.0066, `motorcycle` +0.0022 / −0.0319, `bus` +0.0142 / −0.0042. `train` vẫn IoU = 0 (70.85% pixel thành `car`).
- 8 class thiểu số: mean IoU 0.4818 (PHUOH 0.4422, PHU 0.4457), mean AP 0.6519 (0.5994 / 0.6119).
- Cơ chế: precision và recall cùng tăng (mean precision 0.7597 lên 0.7742, mAcc 0.6926 lên 0.7245) và AP tăng theo. Model phân biệt tốt hơn thật, không phải chỉ dời ngưỡng như `ce_weighted`.
- Nhầm lẫn giảm: `wall`→`fence` 26.03% xuống 11.34%, `traffic sign`→`building` 23.80% xuống 17.16%, `truck`→`car` 26.78% xuống 21.10%, `traffic light`→`building` 19.87% xuống 15.06%, `rider`→`person` 11.46% xuống 6.65%.
- Còn yếu: `motorcycle`→`car` 17.91%, `rider`→`bicycle` tăng 6.48% lên 9.00%, `bus`→`truck` tăng 4.72% lên 6.00%.
- Chi phí train: 4.53 h (2.2 lần PHUOH). sec/iter 0.80 đo đầu run, trung bình 0.82 cả run (p10–p90: 0.76–0.83); có một đoạn chậm 1.0–1.6 s/iter ở iter 14750–16300.
- Chi phí suy luận: 54.78 ms / 18.3 FPS (chậm hơn PHUOH 2.8 lần), TTA 87.59 ms / 11.4 FPS; peak GPU 1.06 GB; `best.pt` 104.5 MB. p90 không TTA là 68.88 ms, nên số đo có nhiễu.

### Kết luận và việc tiếp theo

- `segformer_b2__gpu_12g__PHU` là run tốt nhất của PHU, theo minival (0.5692) và cả trên test (0.6327, TTA 0.6410).
- Chưa tách được phần đóng góp của `ohem` ở B2; trên B1 thì `ohem` ≈ `ce`.
- Minival còn tăng ở iter cuối, nên B2 có thể hưởng lợi từ train dài hơn (30000–40000 iter, khoảng 7–9 h). Cũng có thể thử ensemble B2 với PHUHR (720, mạnh ở vật mảnh).
- `train` vẫn IoU = 0 ở mọi run: cần dữ liệu thêm (Thư, ưu tiên P1).
- Trước khi dùng B2 làm model chính: kiểm tra với Nam và Việt Anh để không trùng model (README §0.3) và ghi vào bảng nhận model (`pipeline.md` §11).
