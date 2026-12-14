# Tổng hợp SegFormer-B0 (Nguyễn Việt Anh · `VANH`)

Cập nhật 13/12/2026. Đây là trang đọc nhanh cho cả nhóm và để tổng hợp vào `main`. Chi tiết, biểu đồ, IoU 19 lớp, ma trận nhầm lẫn và ảnh ví dụ nằm trong [MODEL_REPORT.html](MODEL_REPORT.html) (tải file về rồi mở bằng trình duyệt; GitHub không hiển thị trực tiếp).

## 1. Bài toán và dữ liệu

- SegFormer-B0 (3,72 triệu tham số, `best.pt` 14,3 MB), khởi tạo từ `nvidia/segformer-b0-finetuned-cityscapes-1024-1024`.
- 19 lớp BDD100K, chấm ở 1280×720. Train trên Tesla T4 (Kaggle), FP16, seed 42.
- Mini-val 500 ảnh để chọn checkpoint; test BDD100K 1.000 ảnh; Bonus Test (BN1) 996 ảnh, mỗi ca sáng, chiều, tối 332 ảnh.
- Dữ liệu Stage 1: v0 6.500 (BDD100K gốc) · v1, v2 8.900 · v3 9.229 · v4–v8 8.017 (6.500 gốc + 1.517 Bonus Final đã cả nhóm QC). Stage 2 (từ v1) chạy trên 6.500 ảnh BDD100K gốc.
- Bonus Final bổ sung ảnh cho lớp yếu và ảnh tối, gồm cả ảnh thật và ảnh AI sinh: ít nhất 1.046/1.517 ảnh train (`phu_dark`, `phu_night`, `m33`) và 174/996 ảnh Bonus Test là ảnh tổng hợp, trong đó 108 ảnh Bonus Test được vẽ lại từ ảnh BDD100K train. Đánh giá chính là test BDD100K gốc; Bonus Test là đánh giá bổ sung.

## 2. Kết quả (mIoU %, run đại diện mỗi lượt)

Zero-shot Cityscapes: **44,31** trên test BDD100K.

| Lượt | Thay đổi chính | Mini-val | Test | Flip | MS-Flip | BN1 | BN1 Flip |
|---|---|---:|---:|---:|---:|---:|---:|
| v0 S1 | CE, light_crop, 20 epoch | 50,68 | 57,34 | 57,88 | — | — | — |
| v1 S2 | Thêm ACDC, NightCity, Mapillary; 2 giai đoạn | 51,13 | 57,96 | 59,17 | — | — | — |
| v2 S2 | CE + Dice, cosine, RareCrop, 720p | 53,85 | 59,25 | 59,75 | — | — | — |
| v3 S2 | Thêm dữ liệu AL/SAM | 53,62 | 59,53 | 60,10 | — | — | — |
| v4 S2 | Bonus Final đã QC | 52,51 | 59,80 | 60,11 | — | — | — |
| v5 S2 | EMA, base_short 720, Lovász ở Stage 2 | 52,60 | 59,68 | 60,03 | 60,82 | 56,88 | 57,29 |
| **v6 S2** | Cân lại RareCrop, CE + Dice | 52,83 | **60,11** | **60,39** | **60,90** | 56,94 | 57,24 |
| v7 S2 | OHEM ở Stage 1 | 52,45 | 59,81 | 60,17 | 60,62 | 56,66 | 57,00 |
| **v8 S1** | v6 + BLV | **53,25** | 59,26 | 59,82 | 60,22 | 56,76 | 57,27 |

Gộp test BDD100K + BN1 (1.996 ảnh, thường / Flip): v5 S2 59,65 / 60,04 · v6 S2 59,72 / 60,04 · v7 S2 59,40 / 59,76 · v8 S1 59,47 / 59,95.

Loại 108 ảnh Bonus Test được AI vẽ lại từ BDD100K train (mIoU %, thường / Flip):

| Checkpoint | Bonus Test 996 ảnh | Đã loại, 888 ảnh | Gộp 1.996 ảnh | Gộp đã loại, 1.888 ảnh |
|---|---:|---:|---:|---:|
| v6 Stage 2 | 56,94 / 57,24 | 58,64 / 58,95 | 59,72 / 60,04 | 60,97 / 61,30 |
| v8 Stage 1 | 56,76 / 57,27 | 58,52 / 59,06 | 59,47 / 59,95 | 60,73 / 61,23 |

Bỏ 108 ảnh thì điểm tăng, nên số công bố không bị đội lên bởi các ảnh này. Chúng đều là ảnh đêm nên phần tăng cũng phản ánh việc tập còn lại ít ảnh tối hơn.

## 3. Checkpoint

**Checkpoint chính: v8 Stage 1** (`segformer_b0__kaggle_vanh_v8_blv_e26_b4_a2`), chọn trên mini-val và 217 ảnh bonus val, không dựa trên test.

| Checkpoint | Mini-val (500) | Bonus val (217) | Trung bình mIoU hai tập | mIoU gộp 717 ảnh |
|---|---:|---:|---:|---:|
| v6 Stage 2 | 52,83 | 57,59 | 55,21 | 58,44 |
| **v8 Stage 1** | **53,25** | **58,13** | **55,69** | **58,84** |

- Hai cách tổng hợp cùng cho v8 Stage 1 đứng trên. Cột trung bình coi hai tập ngang nhau; cột gộp cộng ma trận nhầm lẫn nên mỗi pixel có trọng số như nhau.
- Bonus val được chấm sau khi train, trên RTX 4050. 147/217 ảnh của tập này là ảnh AI sinh.
- v6 Stage 2 (`segformer_b0__kaggle_vanh_v6_ema_bal720_e26_b4_a2__adapt_dice_e5`) giữ làm tham chiếu vì có điểm test BDD100K cao nhất (60,11 so với 59,26); IoU `rider` của v8 thấp hơn khoảng 7 điểm.

| Checkpoint | SHA-256 của `best.pt` (không lưu trong git) |
|---|---|
| v8 Stage 1 | `fbe69abff9c8723c82d18c13765b126b4fed0c805197b79ae81ff5e6bbca384f` |
| v6 Stage 2 | `68707ace0b6122549cf183340e94e035331fa749f31f575ef0a50b88d34bfa29` |

- Tốc độ trên T4, batch 1, 720p: v6 S2 đạt 17,63 FPS thường, 8,75 FPS Flip. MS-Flip chưa benchmark.

## 4. Điểm yếu và giới hạn

- Ảnh tối kém nhất: trên BN1, mIoU tối thấp hơn chiều khoảng 22 điểm.
- Lớp yếu trên test (v6 S2): `train` 0, `wall` 33,9, `rider` 46,2, `truck` 47,8.
- Mỗi cấu hình chỉ chạy một seed và test đã được xem qua nhiều vòng; chênh lệch dưới khoảng 1 điểm không đủ để kết luận.
- Ngân sách: 20 run, 293.093 optimizer step, 37,2 giờ GPU.

## 5. Phạm vi số liệu

- Mọi số trong bảng đều có file output trong `results/`.
- v4 không có kết quả BN1: file `metrics_test_bn1.json` của run này là bản sao của test BDD100K.
- Một số phép đo cũ chỉ còn trong ghi chép, liệt kê ở phụ lục của [FINETUNE_REPORT.md](FINETUNE_REPORT.md).

## 6. Tìm gì ở đâu

| Cần | Đường dẫn |
|---|---|
| Số liệu gốc từng run | `results/<run_name>/`, bảng chung `results/leaderboard.csv` |
| Sinh lại báo cáo | `python scripts/build_model_report.py` |
| Code train, đánh giá | `src/`, `configs/` |
| Notebook từng lượt | `notebooks/kaggle_train_v*.ipynb` (v4 là `kaggle_train_final_bn1.ipynb`) |
| Nhật ký tiến độ | [PROGRESS.md](PROGRESS.md), [train_history.csv](train_history.csv), `runs/`, [FINETUNE_REPORT.md](FINETUNE_REPORT.md) |

**Khi gộp vào `main`:** `results/leaderboard.csv`, `results/data_stats/` và `results/compare/` trùng tên với nhánh `phu` và `LuuNam` nên được nối, không ghi đè. `README.md` của `vanh` là trang giới thiệu riêng của nhánh, `main` giữ README của nhóm.
