# Phân tích nhầm lẫn · `segformer_b0__kaggle_vanh_v7_ohem_ema720_e26_b4_a2__adapt_dice_e5`

| Đánh giá | Số ảnh | Scales | Flip | mIoU | mAP |
|---|---:|---|---|---:|---:|
| `test` | 1000 | 1.0 | False | 59.81% | 75.88% |
| `test_tta` | 1000 | 1.0 | True | 60.17% | 76.40% |
| `test_ms_tta` | 1000 | 0.75 1.0 1.25 1.5 | True | 60.62% | 77.07% |
| `test_bn1` | 996 | 1.0 | False | 56.66% | 76.61% |
| `test_bn1_tta` | 996 | 1.0 | True | 57.00% | 77.11% |

## `test` — lớp yếu bị nhầm sang đâu (% pixel GT)

| Lớp | IoU | Recall | Nhầm nhiều nhất |
|---|---:|---:|---|
| `wall` | 36.61% | 51.26% | `building` 20.1%, `fence` 9.5%, `vegetation` 6.3% |
| `fence` | 50.10% | 65.41% | `building` 8.8%, `vegetation` 8.5%, `wall` 7.1% |
| `pole` | 48.75% | 58.74% | `building` 19.9%, `vegetation` 10.5%, `sky` 4.9% |
| `terrain` | 49.59% | 65.65% | `vegetation` 13.8%, `road` 9.5%, `sidewalk` 7.7% |
| `rider` | 44.60% | 62.44% | `bicycle` 10.9%, `person` 8.0%, `car` 6.2% |
| `truck` | 46.47% | 55.46% | `car` 31.3%, `building` 6.3%, `road` 3.4% |
| `train` | 0.08% | 0.08% | `car` 73.1%, `truck` 8.7%, `road` 6.2% |

## `test_tta` — lớp yếu bị nhầm sang đâu (% pixel GT)

| Lớp | IoU | Recall | Nhầm nhiều nhất |
|---|---:|---:|---|
| `wall` | 36.82% | 51.39% | `building` 19.9%, `fence` 9.5%, `vegetation` 6.2% |
| `fence` | 50.69% | 64.96% | `building` 8.8%, `vegetation` 8.4%, `wall` 7.7% |
| `pole` | 48.89% | 59.50% | `building` 19.5%, `vegetation` 10.3%, `sky` 4.8% |
| `terrain` | 49.51% | 65.62% | `vegetation` 14.0%, `road` 9.2%, `sidewalk` 7.7% |
| `rider` | 44.44% | 62.37% | `bicycle` 9.8%, `person` 8.3%, `car` 6.9% |
| `truck` | 47.01% | 55.68% | `car` 30.9%, `building` 6.1%, `road` 3.4% |
| `train` | 0.00% | 0.00% | `car` 73.1%, `truck` 8.4%, `road` 6.4% |

## `test_ms_tta` — lớp yếu bị nhầm sang đâu (% pixel GT)

| Lớp | IoU | Recall | Nhầm nhiều nhất |
|---|---:|---:|---|
| `wall` | 36.42% | 49.18% | `building` 21.4%, `fence` 9.5%, `road` 6.6% |
| `fence` | 50.77% | 63.45% | `building` 9.8%, `vegetation` 9.5%, `wall` 6.8% |
| `pole` | 50.74% | 60.07% | `building` 19.4%, `vegetation` 10.1%, `sky` 4.6% |
| `terrain` | 49.49% | 65.64% | `vegetation` 14.0%, `road` 10.3%, `sidewalk` 6.8% |
| `rider` | 44.14% | 60.18% | `person` 12.5%, `bicycle` 8.6%, `car` 6.2% |
| `truck` | 46.67% | 55.76% | `car` 31.2%, `building` 6.0%, `road` 3.6% |
| `train` | 0.00% | 0.00% | `car` 72.9%, `truck` 8.1%, `road` 6.7% |

## `test_bn1` — lớp yếu bị nhầm sang đâu (% pixel GT)

| Lớp | IoU | Recall | Nhầm nhiều nhất |
|---|---:|---:|---|
| `wall` | 34.62% | 39.32% | `building` 13.6%, `road` 13.5%, `sidewalk` 11.6% |
| `fence` | 37.97% | 47.35% | `building` 16.1%, `vegetation` 9.9%, `road` 7.8% |
| `pole` | 45.40% | 54.11% | `building` 15.4%, `vegetation` 11.5%, `sky` 8.1% |
| `terrain` | 44.49% | 68.29% | `road` 12.7%, `vegetation` 8.6%, `sidewalk` 7.0% |
| `rider` | 52.93% | 61.66% | `motorcycle` 12.7%, `person` 7.3%, `bicycle` 5.0% |
| `truck` | 39.96% | 54.45% | `car` 22.6%, `building` 9.2%, `bus` 4.1% |
| `train` | 55.65% | 60.82% | `building` 20.2%, `bus` 6.8%, `road` 3.7% |

## `test_bn1_tta` — lớp yếu bị nhầm sang đâu (% pixel GT)

| Lớp | IoU | Recall | Nhầm nhiều nhất |
|---|---:|---:|---|
| `wall` | 34.42% | 38.89% | `building` 14.1%, `road` 13.7%, `sidewalk` 11.5% |
| `fence` | 37.99% | 46.96% | `building` 16.4%, `vegetation` 10.0%, `road` 7.9% |
| `pole` | 45.78% | 55.13% | `building` 15.2%, `vegetation` 11.2%, `sky` 8.0% |
| `terrain` | 45.01% | 68.58% | `road` 12.9%, `vegetation` 8.4%, `sidewalk` 6.8% |
| `rider` | 53.59% | 62.12% | `motorcycle` 12.5%, `person` 7.1%, `bicycle` 4.9% |
| `truck` | 40.37% | 55.63% | `car` 22.6%, `building` 8.5%, `bus` 4.0% |
| `train` | 56.41% | 61.43% | `building` 19.6%, `bus` 6.8%, `road` 3.8% |
