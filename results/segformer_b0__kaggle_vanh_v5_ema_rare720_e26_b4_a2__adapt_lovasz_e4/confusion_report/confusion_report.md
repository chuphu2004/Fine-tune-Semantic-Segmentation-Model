# Phân tích nhầm lẫn · `segformer_b0__kaggle_vanh_v5_ema_rare720_e26_b4_a2__adapt_lovasz_e4`

| Đánh giá | Số ảnh | Scales | Flip | mIoU | mAP |
|---|---:|---|---|---:|---:|
| `test` | 1000 | 1.0 | False | 59.68% | 76.31% |
| `test_tta` | 1000 | 1.0 | True | 60.03% | 76.85% |
| `test_ms_tta` | 1000 | 0.75 1.0 1.25 1.5 | True | 60.82% | 77.60% |
| `test_bn1` | 996 | 1.0 | False | 56.88% | 76.54% |
| `test_bn1_tta` | 996 | 1.0 | True | 57.29% | 77.08% |

## `test` — lớp yếu bị nhầm sang đâu (% pixel GT)

| Lớp | IoU | Recall | Nhầm nhiều nhất |
|---|---:|---:|---|
| `wall` | 36.41% | 52.81% | `building` 17.1%, `fence` 11.0%, `road` 6.0% |
| `fence` | 49.39% | 67.36% | `vegetation` 7.7%, `building` 7.4%, `wall` 7.0% |
| `pole` | 49.95% | 62.69% | `building` 17.8%, `vegetation` 9.0%, `sky` 4.2% |
| `terrain` | 49.18% | 68.44% | `vegetation` 12.8%, `road` 7.8%, `sidewalk` 7.6% |
| `rider` | 45.61% | 67.56% | `bicycle` 9.6%, `motorcycle` 7.2%, `person` 6.0% |
| `truck` | 46.83% | 57.66% | `car` 29.0%, `building` 6.2%, `road` 3.5% |
| `train` | 0.00% | 0.00% | `car` 72.9%, `truck` 8.5%, `road` 5.3% |

## `test_tta` — lớp yếu bị nhầm sang đâu (% pixel GT)

| Lớp | IoU | Recall | Nhầm nhiều nhất |
|---|---:|---:|---|
| `wall` | 36.68% | 53.17% | `building` 17.4%, `fence` 10.1%, `road` 6.3% |
| `fence` | 49.66% | 66.86% | `vegetation` 7.6%, `building` 7.6%, `wall` 7.4% |
| `pole` | 50.02% | 63.48% | `building` 17.4%, `vegetation` 8.8%, `sky` 4.1% |
| `terrain` | 49.03% | 68.32% | `vegetation` 12.7%, `road` 8.0%, `sidewalk` 7.7% |
| `rider` | 44.18% | 68.29% | `bicycle` 9.4%, `motorcycle` 7.6%, `person` 5.1% |
| `truck` | 47.61% | 58.36% | `car` 28.6%, `building` 5.9%, `road` 3.4% |
| `train` | 0.00% | 0.00% | `car` 72.9%, `truck` 8.4%, `road` 5.3% |

## `test_ms_tta` — lớp yếu bị nhầm sang đâu (% pixel GT)

| Lớp | IoU | Recall | Nhầm nhiều nhất |
|---|---:|---:|---|
| `wall` | 37.20% | 50.30% | `building` 18.5%, `fence` 10.3%, `road` 6.7% |
| `fence` | 50.26% | 65.32% | `building` 8.7%, `vegetation` 8.7%, `wall` 6.3% |
| `pole` | 52.11% | 64.14% | `building` 17.2%, `vegetation` 8.7%, `sky` 3.9% |
| `terrain` | 49.27% | 68.76% | `vegetation` 13.0%, `road` 8.5%, `sidewalk` 6.7% |
| `rider` | 44.88% | 68.04% | `bicycle` 8.5%, `motorcycle` 7.2%, `person` 6.9% |
| `truck` | 47.08% | 58.05% | `car` 29.3%, `building` 5.8%, `road` 3.6% |
| `train` | 0.00% | 0.00% | `car` 72.9%, `truck` 8.3%, `road` 5.6% |

## `test_bn1` — lớp yếu bị nhầm sang đâu (% pixel GT)

| Lớp | IoU | Recall | Nhầm nhiều nhất |
|---|---:|---:|---|
| `wall` | 35.21% | 42.34% | `building` 12.7%, `road` 12.6%, `sidewalk` 10.2% |
| `fence` | 37.04% | 47.74% | `building` 14.7%, `vegetation` 9.1%, `road` 7.0% |
| `pole` | 46.46% | 57.27% | `building` 14.0%, `vegetation` 10.3%, `sky` 7.3% |
| `terrain` | 43.80% | 71.04% | `road` 11.3%, `sidewalk` 7.5%, `vegetation` 6.8% |
| `rider` | 53.83% | 63.65% | `motorcycle` 12.4%, `person` 7.5%, `bicycle` 4.7% |
| `truck` | 39.28% | 56.50% | `car` 20.5%, `building` 8.8%, `bus` 4.9% |
| `train` | 56.33% | 63.23% | `building` 18.7%, `bus` 6.2%, `road` 3.1% |

## `test_bn1_tta` — lớp yếu bị nhầm sang đâu (% pixel GT)

| Lớp | IoU | Recall | Nhầm nhiều nhất |
|---|---:|---:|---|
| `wall` | 35.46% | 42.53% | `building` 12.6%, `road` 12.4%, `sidewalk` 10.3% |
| `fence` | 37.31% | 47.57% | `building` 14.7%, `vegetation` 9.2%, `road` 7.0% |
| `pole` | 46.81% | 58.37% | `building` 13.8%, `vegetation` 10.1%, `sky` 7.1% |
| `terrain` | 44.19% | 71.28% | `road` 11.2%, `sidewalk` 7.3%, `vegetation` 6.8% |
| `rider` | 54.62% | 64.41% | `motorcycle` 12.2%, `person` 7.3%, `bicycle` 4.7% |
| `truck` | 39.94% | 57.18% | `car` 20.8%, `building` 8.4%, `bus` 4.2% |
| `train` | 56.32% | 63.05% | `building` 18.6%, `bus` 6.2%, `road` 3.5% |
