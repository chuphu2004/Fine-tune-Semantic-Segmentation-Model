# Phân tích nhầm lẫn · `segformer_b0__kaggle_vanh_v6_ema_bal720_e26_b4_a2__adapt_dice_e5`

| Đánh giá | Số ảnh | Scales | Flip | mIoU | mAP |
|---|---:|---|---|---:|---:|
| `test` | 1000 | 1.0 | False | 60.11% | 76.12% |
| `test_tta` | 1000 | 1.0 | True | 60.39% | 76.59% |
| `test_ms_tta` | 1000 | 0.75 1.0 1.25 1.5 | True | 60.90% | 77.35% |
| `test_bn1` | 996 | 1.0 | False | 56.94% | 76.62% |
| `test_bn1_tta` | 996 | 1.0 | True | 57.24% | 77.10% |

## `test` — lớp yếu bị nhầm sang đâu (% pixel GT)

| Lớp | IoU | Recall | Nhầm nhiều nhất |
|---|---:|---:|---|
| `wall` | 33.89% | 47.92% | `building` 19.1%, `fence` 13.1%, `road` 6.6% |
| `fence` | 49.25% | 65.77% | `building` 8.3%, `vegetation` 8.0%, `wall` 7.5% |
| `pole` | 49.46% | 60.08% | `building` 19.2%, `vegetation` 10.1%, `sky` 4.6% |
| `terrain` | 49.48% | 66.03% | `vegetation` 13.9%, `road` 8.7%, `sidewalk` 7.9% |
| `rider` | 46.17% | 64.86% | `bicycle` 10.1%, `motorcycle` 7.0%, `person` 6.8% |
| `truck` | 47.75% | 57.29% | `car` 29.4%, `building` 6.4%, `road` 3.8% |
| `train` | 0.00% | 0.00% | `car` 73.1%, `truck` 8.8%, `road` 6.2% |

## `test_tta` — lớp yếu bị nhầm sang đâu (% pixel GT)

| Lớp | IoU | Recall | Nhầm nhiều nhất |
|---|---:|---:|---|
| `wall` | 34.14% | 47.85% | `building` 19.0%, `fence` 13.1%, `road` 6.7% |
| `fence` | 49.57% | 65.26% | `building` 8.6%, `vegetation` 8.1%, `wall` 7.7% |
| `pole` | 49.49% | 60.86% | `building` 18.8%, `vegetation` 10.0%, `sky` 4.5% |
| `terrain` | 49.37% | 65.85% | `vegetation` 13.9%, `road` 8.9%, `sidewalk` 8.0% |
| `rider` | 44.88% | 65.63% | `bicycle` 9.1%, `person` 6.8%, `motorcycle` 6.8% |
| `truck` | 48.28% | 57.76% | `car` 29.2%, `building` 6.2%, `road` 3.8% |
| `train` | 0.00% | 0.00% | `car` 73.2%, `truck` 8.5%, `road` 6.4% |

## `test_ms_tta` — lớp yếu bị nhầm sang đâu (% pixel GT)

| Lớp | IoU | Recall | Nhầm nhiều nhất |
|---|---:|---:|---|
| `wall` | 33.60% | 45.34% | `building` 20.1%, `fence` 13.7%, `road` 7.1% |
| `fence` | 49.86% | 63.70% | `building` 9.5%, `vegetation` 9.1%, `wall` 7.0% |
| `pole` | 51.49% | 61.38% | `building` 18.8%, `vegetation` 9.7%, `sky` 4.3% |
| `terrain` | 49.55% | 65.94% | `vegetation` 14.4%, `road` 9.6%, `sidewalk` 6.9% |
| `rider` | 45.39% | 64.72% | `person` 8.8%, `bicycle` 8.6%, `motorcycle` 6.7% |
| `truck` | 47.72% | 57.45% | `car` 29.8%, `building` 6.1%, `road` 4.0% |
| `train` | 0.00% | 0.00% | `car` 73.0%, `truck` 8.1%, `road` 6.6% |

## `test_bn1` — lớp yếu bị nhầm sang đâu (% pixel GT)

| Lớp | IoU | Recall | Nhầm nhiều nhất |
|---|---:|---:|---|
| `wall` | 34.26% | 39.21% | `building` 14.0%, `road` 13.1%, `sidewalk` 11.5% |
| `fence` | 37.82% | 47.58% | `building` 15.9%, `vegetation` 9.8%, `road` 7.7% |
| `pole` | 45.84% | 54.81% | `building` 15.5%, `vegetation` 11.3%, `sky` 7.7% |
| `terrain` | 45.30% | 68.57% | `road` 12.9%, `vegetation` 7.9%, `sidewalk` 7.1% |
| `rider` | 53.53% | 61.99% | `motorcycle` 13.4%, `person` 7.2%, `bicycle` 4.6% |
| `truck` | 38.83% | 55.17% | `car` 22.3%, `building` 8.9%, `bus` 4.0% |
| `train` | 56.31% | 62.46% | `building` 19.6%, `bus` 5.7%, `road` 3.7% |

## `test_bn1_tta` — lớp yếu bị nhầm sang đâu (% pixel GT)

| Lớp | IoU | Recall | Nhầm nhiều nhất |
|---|---:|---:|---|
| `wall` | 34.15% | 38.97% | `building` 14.0%, `road` 13.2%, `sidewalk` 11.4% |
| `fence` | 37.82% | 47.23% | `building` 16.1%, `vegetation` 9.9%, `road` 7.8% |
| `pole` | 46.20% | 55.93% | `building` 15.3%, `vegetation` 10.9%, `sky` 7.5% |
| `terrain` | 45.47% | 68.55% | `road` 12.8%, `vegetation` 8.2%, `sidewalk` 7.0% |
| `rider` | 54.38% | 62.81% | `motorcycle` 13.3%, `person` 6.6%, `bicycle` 4.7% |
| `truck` | 39.31% | 55.81% | `car` 22.7%, `building` 8.4%, `road` 3.7% |
| `train` | 56.30% | 62.21% | `building` 19.1%, `bus` 6.0%, `road` 4.0% |
