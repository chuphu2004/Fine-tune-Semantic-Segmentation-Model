# Benchmark — PHU

Đo bằng `scripts/benchmark.py` trên NVIDIA GeForce RTX 3060 12 GB, bf16: ngày 2026-12-05 cho zero-shot B1, PHU, PHUW; ngày 2026-12-06 cho các run của queue (PHUHR, PHUOH, PHULONG, B2).
Thiết lập giống lúc chấm điểm (pipeline.md §7): 1 ảnh test, resize về 512×910, logits upsample về 720×1280 rồi argmax, batch 1, 10 lần khởi động + 100 lần đo. Riêng `segformer_b1__gpu_12g__PHUHR` đo ở 720×1280 vì eval theo `base_short` = 720.
Số liệu gốc: `results/<run>/benchmark.json`.

## Suy luận

| Run | Tham số (M) | best.pt (MB) | Latency mean (ms) | p50 / p90 (ms) | FPS | Latency TTA (ms) | FPS TTA | Peak GPU (GB) |
|---|---|---|---|---|---|---|---|---|
| `segformer_b1__zeroshot` | 13.68 | — | 20.57 | 20.50 / 21.48 | 48.62 | 39.76 | 25.15 | 0.40 |
| `segformer_b1__gpu_12g__PHU` | 13.68 | 52.3 | 21.26 | 20.47 / 22.23 | 47.03 | 40.72 | 24.56 | 0.40 |
| `segformer_b1__gpu_12g__PHUW` | 13.68 | 52.3 | 22.63 | 22.05 / 25.26 | 44.18 | 39.07 | 25.60 | 0.40 |
| `segformer_b1__gpu_12g__PHUHR` (720×1280) | 13.68 | 52.3 | 35.45 | 35.18 / 36.78 | 28.21 | 69.04 | 14.48 | 0.70 |
| `segformer_b1__gpu_12g__PHUOH` | 13.68 | 52.3 | 19.63 | 19.13 / 21.15 | 50.93 | 37.31 | 26.80 | 0.40 |
| `segformer_b1__gpu_12g__PHULONG` | 13.68 | 52.3 | 21.05 | 21.38 / 22.23 | 47.50 | 40.05 | 24.97 | 0.40 |
| `segformer_b2__gpu_12g__PHU` | 27.36 | 104.5 | 54.78 | 54.31 / 68.88 | 18.25 | 87.59 | 11.42 | 1.06 |

Các run B1 ở 512×910 cùng kiến trúc, nên chênh lệch tốc độ giữa chúng chỉ là nhiễu đo (±2 ms). TTA (flip) gần gấp đôi thời gian suy luận.
PHUHR suy luận ở 720×1280: chậm hơn 1.7 lần, bộ nhớ 0.70 GB.
SegFormer-B2 gấp đôi tham số và chậm hơn B1 khoảng 2.6 lần (54.78 so với 21.26 ms). p90 68.88 ms cho thấy lần đo B2 có nhiễu. Chưa đo `segformer_b2__zeroshot`.

### TTA nhiều scale và ensemble (2026-12-07)

Cùng thiết lập như bảng trên nhưng chỉ đo 50 lần, bằng script ngoài repo gọi `predict` và `timed` của `scripts/benchmark.py`. Hệ số scale nhân vào ảnh 512×910.

| Cấu hình | Latency mean (ms) | Peak GPU (GB) | minival mIoU |
|---|---|---|---|
| `segformer_b2__gpu_12g__PHU` không TTA | 47.58 | 1.06 | 0.5692 |
| B2 flip | 87.68 | 1.07 | 0.5681 |
| B2 flip + scale 1/1.5 | 279.23 | 2.27 | 0.5711 |
| B2 flip + scale 1/1.25/1.5 | 416.79 | 2.27 | 0.5697 |
| B2 flip + scale 0.75/1/1.25/1.5 | 474.19 | 2.27 | 0.5681 |
| `ensemble__b2_hr` (B2@512 + PHUHR@720, 0.6/0.4) | 85.69 | — | 0.5812 |

Lần đo này B2 không TTA ra 47.58 ms, so với 54.78 ms ở bảng trên: đó là nhiễu đo. Ensemble tốn khoảng tổng thời gian của hai model. Eval minival với scale 2.0 ở batch 4 làm tràn 12 GB VRAM nên phải dừng.

## Train

| Run | Profile | batch × accum | crop | Tổng iter | Epoch | sec/iter | Giờ train | Peak GPU train (GB) |
|---|---|---|---|---|---|---|---|---|
| `segformer_b1__gpu_12g__PHU` | `gpu_12g` | 4 × 2 | 512×1024 | 20000 | 24.6 | 0.3612 | 2.00 | 3.08 (smoke test) |
| `segformer_b1__gpu_12g__PHUW` | `gpu_12g` | 4 × 2 | 512×1024 | 20000 | 24.6 | 0.3585 | 1.94 | — |
| `segformer_b1__gpu_12g__PHUHR` | `gpu_12g` | 4 × 2 | 512×1024 | 20000 | 24.6 | 0.3375 | 1.87 | — |
| `segformer_b1__gpu_12g__PHUOH` | `gpu_12g` | 4 × 2 | 512×1024 | 20000 | 24.6 | 0.3580 | 2.02 | — |
| `segformer_b1__gpu_12g__PHULONG` | `gpu_12g` | 4 × 2 | 512×1024 | 40000 | 49.2 | 0.3707 | 4.35 | — |
| `segformer_b2__gpu_12g__PHU` | `gpu_12g` | 4 × 2 | 512×1024 | 20000 | 24.6 | 0.8002 | 4.53 | — |

Epoch = tổng iter × 8 ảnh / 6500 ảnh train. sec/iter đo ở đầu run (iter 11–50). Giờ train không tính thời gian eval minival và lưu checkpoint.
PHUHR train nhanh như run 512 vì crop giữ 512×1024. B2 trung bình 0.82 s/iter cả run, có một đoạn chậm 1.0–1.6 s/iter ở iter 14750–16300.

## Chất lượng (test, 1000 ảnh)

| Run | mIoU | mIoU TTA | mAP | Pixel acc | mAcc | Δ mIoU vs baseline |
|---|---|---|---|---|---|---|
| `segformer_b1__zeroshot` | 0.4677 | — | 0.6081 | 0.8876 | 0.5845 | 0 |
| `segformer_b2__zeroshot` | 0.5048 | — | 0.6506 | 0.8972 | 0.6305 | +0.0371 |
| `segformer_b1__gpu_12g__PHU` | 0.6066 | 0.6159 | 0.7584 | 0.9323 | 0.6974 | +0.1389 |
| `segformer_b1__gpu_12g__PHUW` | 0.5861 | 0.5972 | 0.7569 | 0.9196 | **0.7583** | +0.1184 |
| `segformer_b1__gpu_12g__PHUHR` | 0.6082 | 0.6118 | 0.7717 | 0.9324 | 0.7084 | +0.1405 |
| `segformer_b1__gpu_12g__PHUOH` | 0.6042 | 0.6157 | 0.7433 | 0.9322 | 0.6926 | +0.1365 |
| `segformer_b1__gpu_12g__PHULONG` | 0.6052 | 0.6163 | 0.7506 | 0.9331 | 0.6938 | +0.1375 |
| `segformer_b2__gpu_12g__PHU` | **0.6327** | **0.6410** | **0.7799** | **0.9377** | 0.7245 | **+0.1650** |

Baseline chung: `segformer_b1__zeroshot` (pipeline.md §7). Chọn run trên minival; minival mIoU của từng run ở `results/leaderboard.csv`.
