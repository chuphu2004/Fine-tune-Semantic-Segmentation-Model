# M33 — Fine-tune SegFormer-B0 cho phân đoạn ngữ nghĩa ảnh giao thông

Nhánh `vanh` của Nguyễn Việt Anh. Mã đề M33: fine-tune model phân đoạn 19 lớp trên BDD100K và đo mức thay đổi mIoU, per-class IoU so với model pretrained.

## Kết quả

| Model | Test BDD100K | MS-Flip TTA | Ghi chú |
|---|---:|---:|---|
| Zero-shot Cityscapes | 44,31% | — | Chưa fine-tune |
| **v8 Stage 1 (checkpoint chính)** | 59,26% | 60,22% | Chọn trên mini-val và bonus val |
| v6 Stage 2 (tham chiếu) | 60,11% | 60,90% | Điểm test cao nhất trong v0–v8 |

SegFormer-B0 có 3,72 triệu tham số, đạt khoảng 17,7 FPS ở 1280×720 trên Tesla T4.

- [SUMMARY.md](SUMMARY.md): đọc nhanh.
- [MODEL_REPORT.html](MODEL_REPORT.html): báo cáo đầy đủ (tải về rồi mở bằng trình duyệt).
- [FINETUNE_REPORT.md](FINETUNE_REPORT.md): kỹ thuật đã dùng ở từng lượt và kết quả.
- [PROGRESS.md](PROGRESS.md): nhật ký theo ngày.

## Dữ liệu

| Tập | Số ảnh | Dùng để |
|---|---:|---|
| Train BDD100K (`splits/train.txt`) | 6.500 | Huấn luyện |
| Bonus Final (`data_bn_fn1/train`) | 1.517 | Huấn luyện Stage 1 từ v4 |
| Mini-val (`splits/minival.txt`) | 500 | Chọn checkpoint |
| Test BDD100K (`splits/test.txt`) | 1.000 | Đánh giá chính |
| Bonus val / Bonus Test | 217 / 996 | Chọn giữa hai checkpoint / đánh giá bổ sung |

Ảnh bonus bổ sung lớp yếu và ảnh tối, gồm cả ảnh thật và ảnh AI sinh (chi tiết trong [SUMMARY.md](SUMMARY.md)). Nhánh tích hợp có dữ liệu bonus. Cần chuẩn bị riêng BDD100K và checkpoint.

BDD100K lấy từ Kaggle [`solesensei/solesensei_bdd100k`](https://www.kaggle.com/datasets/solesensei/solesensei_bdd100k), dùng mask semantic có sẵn: PNG một kênh 1280×720, giá trị 0–18 là trainId theo chuẩn Cityscapes, 255 bỏ qua.

## Cách đo

Cộng dồn ma trận nhầm lẫn 19×19 trên toàn tập, đo ở 1280×720, bỏ pixel `255`. `IoU = TP / (TP + FP + FN)`, mIoU là trung bình 19 lớp.

## Chạy lại

Chạy các lệnh từ thư mục gốc của kho trong môi trường riêng cho B0. Dùng `python -m src.segformer_b0.train --help` để xem tham số. Cấu hình mặc định là `configs/data_b0.yaml`, cấu hình mô hình cơ sở là `configs/models/segformer_b0_vanh.yaml`. Các biến thể V8 giữ nguyên tên.

Các lệnh dùng chung tên với pipeline B2 có hậu tố `_vanh`, ví dụ `python -m scripts.update_leaderboard_vanh --help`. Bảng riêng so sánh với B0 zero-shot (44,31%). [Bảng chung](../../results/leaderboard.csv) dùng B1 zero-shot. Notebook lịch sử vẫn dùng gói mã gốc `m33-vanh-code` hoặc nhánh `vanh` theo từng notebook.


Cần PyTorch CUDA 2.6 trở lên và `pip install -r requirements-vanh.txt`.

```bash
# Sinh lại báo cáo HTML từ results/
python scripts/build_model_report.py

# Đánh giá một run (cần results/<run>/config.yaml, checkpoints/<run>/best.pt và dữ liệu)
python -m src.segformer_b0.evaluate --run-name <run> --split test --flip-tta

# Kiểm tra BLV
python -m pytest tests/test_v8.py
```

Huấn luyện chạy trên Kaggle (GPU T4) bằng notebook của từng lượt: `notebooks/kaggle_train_v*.ipynb`, v4 là [kaggle_train_final_bn1.ipynb](../../notebooks/kaggle_train_final_bn1.ipynb), lượt cuối là [kaggle_train_v8_final.ipynb](../../notebooks/kaggle_train_v8_final.ipynb).

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `src/segformer_b0/` | Dataset, augmentation, train, metric, đánh giá, visualization, pre-label |
| `configs/` | Dữ liệu, model và phần cứng |
| `scripts/` | Chuẩn bị dữ liệu, phân tích, sinh báo cáo |
| `splits/` | Danh sách ID chung của nhóm |
| `results/<run_name>/` | Config, log, metrics, ma trận nhầm lẫn của từng run; `results/leaderboard_vanh.csv` |
| `progress/vietanh/` | Báo cáo, nhật ký, lịch sử train |

## License

Code trong repo: [MIT](../../LICENSE). Dữ liệu BDD100K và các dataset bổ sung không thuộc license này và có điều khoản riêng.
