# Benchmark — PHU

Đo bằng `scripts/benchmark.py` ngày 2026-12-05 trên NVIDIA GeForce RTX 3060 12 GB, bf16.
Thiết lập giống lúc chấm điểm (pipeline.md §7): 1 ảnh test, resize về 512×910, logits upsample về 720×1280 rồi argmax, batch 1, 10 lần khởi động + 100 lần đo.
Số liệu gốc: `results/<run>/benchmark.json`.

## Suy luận

| Run | Tham số (M) | best.pt (MB) | Latency mean (ms) | p50 / p90 (ms) | FPS | Latency TTA (ms) | FPS TTA | Peak GPU (GB) |
|---|---|---|---|---|---|---|---|---|
| `segformer_b1__zeroshot` | 13.68 | — | 20.57 | 20.50 / 21.48 | 48.62 | 39.76 | 25.15 | 0.40 |
| `segformer_b1__gpu_12g__PHU` | 13.68 | 52.3 | 21.26 | 20.47 / 22.23 | 47.03 | 40.72 | 24.56 | 0.40 |
| `segformer_b1__gpu_12g__PHUW` | 13.68 | 52.3 | 22.63 | 22.05 / 25.26 | 44.18 | 39.07 | 25.60 | 0.40 |

Ba run cùng kiến trúc SegFormer-B1, nên chênh lệch tốc độ ở đây chỉ là nhiễu đo (±2 ms). TTA (flip) gấp đôi thời gian suy luận.

## Train

| Run | Profile | batch × accum | crop | Tổng iter | Epoch | sec/iter | Giờ train | Peak GPU train (GB) |
|---|---|---|---|---|---|---|---|---|
| `segformer_b1__gpu_12g__PHU` | `gpu_12g` | 4 × 2 | 512×1024 | 20000 | 24.6 | 0.3612 | 2.00 | 3.08 (smoke test) |
| `segformer_b1__gpu_12g__PHUW` | `gpu_12g` | 4 × 2 | 512×1024 | 20000 | 24.6 | 0.3585 | 1.94 | — |

Epoch = 20000 iter × 8 ảnh / 6500 ảnh train. Giờ train không tính thời gian eval minival và lưu checkpoint.

## Chất lượng (test, 1000 ảnh)

| Run | mIoU | mIoU TTA | mAP | Pixel acc | mAcc | Δ mIoU vs baseline |
|---|---|---|---|---|---|---|
| `segformer_b1__zeroshot` | 0.4677 | — | 0.6081 | 0.8876 | 0.5845 | 0 |
| `segformer_b1__gpu_12g__PHU` | **0.6066** | **0.6159** | **0.7584** | **0.9323** | 0.6974 | **+0.1389** |
| `segformer_b1__gpu_12g__PHUW` | 0.5861 | 0.5972 | 0.7569 | 0.9196 | **0.7583** | +0.1184 |
