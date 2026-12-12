# Đánh giá trước lượt train V8 (SegFormer-B0)

Ký hiệu: **[đo]** số lấy từ artifact của dự án, **[giả thuyết]** chưa kiểm chứng, **[ngoài]** kết quả của nghiên cứu khác.

## 1. Hội tụ, lỗi theo lớp, chênh lệch minival và test

- **[đo]** V6 Stage 1 đã bão hòa: minival 52,31% (epoch 14), 52,48% (epoch 22), 52,35% (epoch 26).
- **[đo]** V6 Stage 2: 52,60 → 52,74 → 52,79 → 52,80 → 52,83%. Ba epoch cuối mỗi epoch tăng không quá 0,05 điểm.
- **[đo]** Lỗi lớn trên test (V6 S2, theo pixel lớp thật): sidewalk → road 23,2%, wall → building 19,1% và wall → fence 13,1%, traffic sign → building 20,2%, pole → building 19,2%, rider → bicycle 10,1%.
- **[đo]** Chênh minival 52,83% và test 60,11% đến chủ yếu từ một số lớp, ví dụ traffic light 24,9% (minival) so với 55,0% (test), pole 35,8% so với 49,5%, bus 57,1% so với 76,6%. Ngược lại truck và wall trên minival cao hơn test.
- **[đo]** Minival chỉ có 2 ảnh chứa lớp train, 20 ảnh motorcycle, 26 ảnh rider.
- **[giả thuyết]** Minival (lấy từ split train của BDD) khó hơn hoặc lệch phân bố so với test. Chưa kiểm tra nguyên nhân. Hệ quả: chênh lệch nhỏ trên minival ở lớp hiếm rất nhiễu.
- Test đã được xem qua nhiều vòng, nên chênh lệch test nhỏ không đủ để kết luận.

## 2. Phương án đã xét

| Phương án | Kết luận |
|---|---|
| KD từ teacher (kể cả ensemble của chính mình) | Loại theo yêu cầu |
| Model soup, tiếp tục train từ checkpoint cũ | Loại theo yêu cầu train lại |
| Tăng epoch | Không làm. V6 đã bão hòa ở cả hai stage **[đo]** |
| OHEM (V7), Lovász ở Stage 2 (V5) | Đã thử, không hơn V6 **[đo]** |
| SAM ([BSAM, arXiv 2409.13173](https://arxiv.org/pdf/2409.13173)) | Gấp đôi thời gian mỗi bước, **[ngoài]** mức tăng trên VOC khoảng 0,1–0,4 |
| Pixel contrastive ([ICCV 2021](https://arxiv.org/abs/2101.11939)) | Chứng minh trên model lớn, cần memory bank |
| Head phụ theo biên ([InverseForm](https://arxiv.org/pdf/2104.02745)) | Dự bị cho lỗi biên, code nhiều hơn |
| Augmentation giả lập ảnh đêm | Có thể bị coi là dữ liệu tổng hợp, chưa được nhóm đồng ý |
| **BLV** ([CVPR 2023, arXiv 2306.02061](https://arxiv.org/abs/2306.02061), [code](https://github.com/grantword8/BLV)) | **Chọn** |

## 3. BLV và mức tăng có thể mong đợi

Theo code gốc `fully_sup/mmseg/models/losses/blv_loss.py`: với `q_k` là số pixel của lớp `k`, `c_k = ln(Σq / q_k)`. Khi train, logit được cộng `|clamp(N(0, 4), -1, 1)| · c_k / max(c)`. Inference không đổi.

- **[ngoài]** Bảng 1 của bài báo, SegFormer MiT-B0 trên Cityscapes: mIoU 76,85 → 77,09 (**+0,24**), mIoU lớp đuôi 67,58 → 68,91 (+1,33). Setup của họ (160k bước, 1024×1024, chỉ Cross-Entropy) khác của mình.
- **[giả thuyết]** Trên BDD100K của mình mức tăng có thể nằm quanh con số đó, tức là **nằm trong nhiễu** với 1 seed. Cũng có thể không tăng.

Khác code gốc ở hai điểm:
1. Code gốc chỉ áp BLV cho Cross-Entropy. Theo kế hoạch đã duyệt, V8 áp cho cả CE và Soft Dice (hai loss dùng chung logit đã cộng nhiễu). Phần Dice chưa được bài báo kiểm chứng.
2. Nhiễu được sinh trực tiếp trên GPU. Lớp không có pixel nào được tính như có 1 pixel để tránh `inf`.

## 4. Công thức chốt

| Mục | Stage 1 | Stage 2 |
|---|---|---|
| Khởi tạo | pretrained Cityscapes | `best.pt` Stage 1 của V8 |
| Dữ liệu | 8.017 ảnh | 6.500 ảnh BDD100K gốc |
| Epoch / optimizer steps | 26 / 26.078 | 5 / 4.065 |
| LR đỉnh (head ×4) | 6e-5 | 1,5e-5 |
| Warmup, cosine xuống | 1000, 5% | 200, 10% |
| Loss | 0,75 CE + 0,25 Dice trên logit BLV | như Stage 1 |
| EMA | 0,999 | 0,999 |

Giữ nguyên RareCrop v6, cạnh ngắn 720, crop 640, batch 4 tích lũy 2, FP16, seed 42. Stage 1 dùng warmup 1000 và cosine xuống 5% đúng như V6 đã chạy (kế hoạch ghi 10%, đã sửa theo V6).

**Chọn checkpoint:** minival mỗi epoch, ghi `selection.json` trước khi chấm test. V8 không vượt 0,5282828116757159 thì nộp V6 S2. TTA báo cáo riêng.

## 5. Config và code

- Đã có sẵn: `lr`, `head_lr_mult`, `loss`, `dice_weight`, `lr_schedule`, `min_lr_ratio`, `warmup_iters`, `ema_decay`, `--init-from`, `--epochs`.
- Thêm mới: khối `blv: {enabled, sigma}` trong YAML model; `blv_scale`, `blv_perturb` trong `src/models.py`; `resolve_blv` trong `src/train.py`. Tần suất lớp được đếm từ đúng danh sách ảnh train và lưu vào `config.yaml` (`blv_class_pixels`).
- Kiểm tra trước khi chạy: `python -m pytest tests/test_v8.py`, smoke 300 bước trong notebook (cần mIoU trên 8 ảnh lớn hơn 60%).
