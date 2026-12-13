# Phân tích nhầm lẫn · `segformer_b0__kaggle_vanh_v8_blv_e26_b4_a2`

| Đánh giá | Số ảnh | Scales | Flip | mIoU | mAP |
|---|---:|---|---|---:|---:|
| `test` | 1000 | 1.0 | False | 59.26% | 75.84% |
| `test_tta` | 1000 | 1.0 | True | 59.82% | 76.35% |
| `test_ms_tta` | 1000 | 0.75 1.0 1.25 1.5 | True | 60.22% | 77.25% |
| `test_bn1` | 996 | 1.0 | False | 56.76% | 76.67% |
| `test_bn1_tta` | 996 | 1.0 | True | 57.27% | 77.27% |

## `test` — lớp yếu bị nhầm sang đâu (% pixel GT)

| Lớp | IoU | Recall | Nhầm nhiều nhất |
|---|---:|---:|---|
| `wall` | 33.87% | 45.69% | `building` 24.8%, `fence` 8.9%, `vegetation` 7.6% |
| `fence` | 50.42% | 65.03% | `building` 9.9%, `vegetation` 9.5%, `wall` 5.7% |
| `pole` | 48.41% | 56.54% | `building` 21.3%, `vegetation` 11.2%, `sky` 5.3% |
| `terrain` | 49.62% | 63.84% | `vegetation` 14.1%, `road` 10.6%, `sidewalk` 7.8% |
| `rider` | 38.80% | 63.05% | `bicycle` 9.0%, `person` 7.3%, `car` 6.5% |
| `truck` | 47.14% | 55.09% | `car` 30.7%, `building` 7.0%, `road` 4.1% |
| `train` | 0.00% | 0.00% | `car` 73.3%, `truck` 8.4%, `road` 6.5% |

## `test_tta` — lớp yếu bị nhầm sang đâu (% pixel GT)

| Lớp | IoU | Recall | Nhầm nhiều nhất |
|---|---:|---:|---|
| `wall` | 35.32% | 47.46% | `building` 22.9%, `fence` 8.9%, `vegetation` 7.5% |
| `fence` | 50.59% | 64.84% | `building` 9.8%, `vegetation` 9.5%, `wall` 6.0% |
| `pole` | 48.67% | 57.50% | `building` 20.9%, `vegetation` 11.0%, `sky` 5.1% |
| `terrain` | 49.37% | 63.65% | `vegetation` 14.2%, `road` 10.8%, `sidewalk` 7.7% |
| `rider` | 38.98% | 64.64% | `bicycle` 8.4%, `car` 6.6%, `person` 6.5% |
| `truck` | 47.63% | 55.36% | `car` 30.3%, `building` 6.9%, `road` 4.0% |
| `train` | 0.00% | 0.00% | `car` 73.2%, `truck` 8.1%, `road` 6.6% |

## `test_ms_tta` — lớp yếu bị nhầm sang đâu (% pixel GT)

| Lớp | IoU | Recall | Nhầm nhiều nhất |
|---|---:|---:|---|
| `wall` | 34.19% | 44.36% | `building` 24.3%, `fence` 8.3%, `vegetation` 8.3% |
| `fence` | 51.13% | 62.98% | `vegetation` 10.6%, `building` 10.6%, `wall` 5.5% |
| `pole` | 50.27% | 57.71% | `building` 20.9%, `vegetation` 10.9%, `sky` 5.0% |
| `terrain` | 49.64% | 63.76% | `vegetation` 14.4%, `road` 11.6%, `sidewalk` 7.0% |
| `rider` | 39.94% | 63.73% | `person` 8.4%, `bicycle` 7.9%, `motorcycle` 6.5% |
| `truck` | 47.43% | 55.37% | `car` 31.3%, `building` 6.7%, `road` 4.1% |
| `train` | 0.00% | 0.00% | `car` 73.0%, `truck` 8.1%, `road` 6.6% |

## `test_bn1` — lớp yếu bị nhầm sang đâu (% pixel GT)

| Lớp | IoU | Recall | Nhầm nhiều nhất |
|---|---:|---:|---|
| `wall` | 33.71% | 37.81% | `building` 15.5%, `road` 13.9%, `sidewalk` 11.1% |
| `fence` | 36.23% | 45.04% | `building` 18.8%, `vegetation` 10.2%, `road` 9.0% |
| `pole` | 44.75% | 52.02% | `building` 16.6%, `vegetation` 12.2%, `sky` 8.6% |
| `terrain` | 46.07% | 66.27% | `road` 14.6%, `vegetation` 8.5%, `sidewalk` 7.3% |
| `rider` | 55.44% | 64.65% | `motorcycle` 12.3%, `person` 5.3%, `bicycle` 4.3% |
| `truck` | 39.02% | 51.75% | `car` 23.7%, `building` 11.0%, `bus` 4.0% |
| `train` | 54.83% | 59.97% | `building` 21.9%, `road` 4.9%, `bus` 4.4% |

## `test_bn1_tta` — lớp yếu bị nhầm sang đâu (% pixel GT)

| Lớp | IoU | Recall | Nhầm nhiều nhất |
|---|---:|---:|---|
| `wall` | 33.97% | 38.09% | `building` 15.3%, `road` 14.3%, `sidewalk` 10.6% |
| `fence` | 36.60% | 45.03% | `building` 18.8%, `vegetation` 10.2%, `road` 8.8% |
| `pole` | 45.20% | 53.13% | `building` 16.5%, `vegetation` 11.9%, `sky` 8.3% |
| `terrain` | 46.49% | 66.33% | `road` 14.7%, `vegetation` 8.7%, `sidewalk` 7.1% |
| `rider` | 56.16% | 65.23% | `motorcycle` 12.4%, `person` 4.9%, `bicycle` 4.2% |
| `truck` | 40.28% | 52.71% | `car` 24.1%, `building` 10.3%, `road` 3.8% |
| `train` | 54.84% | 59.92% | `building` 21.3%, `road` 5.2%, `bus` 5.0% |
