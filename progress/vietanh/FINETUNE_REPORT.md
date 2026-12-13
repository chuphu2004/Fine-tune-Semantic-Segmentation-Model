# Fine-tune SegFormer-B0: giải pháp và kết quả (v0–v8)

Khởi tạo từ `nvidia/segformer-b0-finetuned-cityscapes-1024-1024`. Train trên Tesla T4 (Kaggle), FP16, seed 42. Zero-shot đạt 44,31% mIoU trên test BDD100K.

## 1. Dữ liệu từng lượt

| Lượt | Dữ liệu Stage 1 | Số ảnh |
|---|---|---:|
| v0 | BDD100K gốc | 6.500 |
| v1, v2 | Thêm ACDC 600, NightCity 1.000, Mapillary 800 | 8.900 |
| v3 | Thêm 150 ảnh Active Learning + SAM và 179 ảnh `bdd_enrich_seg` | 9.229 |
| v4–v8 | 6.500 gốc + 1.517 Bonus Final đã cả nhóm QC | 8.017 |

Từ v1, Stage 2 fine-tune tiếp trên 6.500 ảnh BDD100K gốc.

- Ảnh ngoài được lọc theo lớp yếu, đổi nhãn về 19 trainId, cắt 16:9 rồi đưa về 1280×720.
- Bonus Final bổ sung lớp yếu và ảnh tối, gồm cả ảnh thật và ảnh AI sinh. Ít nhất 1.046/1.517 ảnh train (`phu_dark`, `phu_night`, `m33`) là ảnh tổng hợp.

## 2. Kỹ thuật đã dùng

| Kỹ thuật | Lượt | Mô tả | Kết quả quan sát được |
|---|---|---|---|
| Light crop | v0, v1 | 50% crop chứa pixel đèn giao thông | Hơn crop thường trên mini-val ở v0 |
| RareCrop | v2–v8 | Ưu tiên crop chứa lớp yếu, có trọng số theo lớp | Đi cùng mức tăng ở pole, traffic light, traffic sign |
| CE + 0,25 Soft Dice | v2–v8 | Dice chỉ tính trên lớp có mặt | v2 đổi nhiều yếu tố cùng lúc nên không tách được riêng |
| Cosine LR, head ×4 | v2–v8 | LR backbone 6e-5, warmup 1.000 bước | Thuộc cấu hình nền từ v2 |
| Crop 640, eval 720p | v2–v8 | Từ v5, cạnh ngắn khi train nâng lên 720 | Khớp kích thước vật thể giữa train và test |
| Hai giai đoạn | v1–v8 | Stage 2 LR đỉnh 1,5e-5 trên BDD100K gốc | v6 tăng 59,78% → 60,11% |
| EMA 0,999 | v5–v8 | Trung bình trượt trọng số | Thuộc cấu hình nền từ v5 |
| Lovász ở Stage 2 | v5 | 0,5 CE + 0,5 Lovász | bicycle giảm so với v4; không dùng tiếp |
| OHEM | v7 | Ngưỡng 0,7, giữ tối thiểu 100.000 pixel | Hơn v6 ở wall, fence; mIoU thấp hơn 0,30 điểm |
| BLV (CVPR 2023) | v8 | Cộng nhiễu logit theo tần suất lớp, σ=4 | So với v6: mini-val +0,42, test −0,84 điểm |
| TTA | v0–v8 | Flip (2 lượt); MS-Flip (8 lượt, thang 0,75–1,5) | Trên v6: +0,28 và +0,79 điểm |

## 3. Kết quả

mIoU %, run đại diện mỗi lượt.

| Lượt | Mini-val | Test | Flip | MS-Flip | BN1 | BN1 Flip |
|---|---:|---:|---:|---:|---:|---:|
| v0 S1 | 50,68 | 57,34 | 57,88 | — | — | — |
| v1 S2 | 51,13 | 57,96 | 59,17 | — | — | — |
| v2 S2 | 53,85 | 59,25 | 59,75 | — | — | — |
| v3 S2 | 53,62 | 59,53 | 60,10 | — | — | — |
| v4 S2 | 52,51 | 59,80 | 60,11 | — | — | — |
| v5 S2 | 52,60 | 59,68 | 60,03 | 60,82 | 56,88 | 57,29 |
| v6 S2 | 52,83 | 60,11 | 60,39 | 60,90 | 56,94 | 57,24 |
| v7 S2 | 52,45 | 59,81 | 60,17 | 60,62 | 56,66 | 57,00 |
| v8 S1 | 53,25 | 59,26 | 59,82 | 60,22 | 56,76 | 57,27 |

## 4. Kết luận

- Mức tăng lớn nhất đến từ việc fine-tune trên BDD100K (44,31% → 57,34% ở v0). Các lượt sau thêm khoảng 2,8 điểm.
- Checkpoint chính là v8 Stage 1, chọn trên mini-val cộng bonus val. v6 Stage 2 có điểm test BDD100K cao nhất.
- Lớp yếu còn lại: train (gần 0 trên test BDD100K), wall, rider, truck.
- Ảnh tối là nhóm khó nhất, thấp hơn ảnh chiều khoảng 22 điểm trên BN1.
- Giới hạn: mỗi cấu hình chạy một seed và test được xem qua nhiều lượt, nên chênh lệch dưới khoảng 1 điểm không đủ để xếp hạng.

## Phụ lục: số chỉ có trong ghi chép †

Các số sau không còn file output gốc, không dùng trong bảng và kết luận.

| Phép đo | Giá trị |
|---|---|
| v0 Colab CE 8.000 bước, mini-val / test | 49,83 / 56,92 |
| v0 pilot 10 epoch, CE thường / CE crop đèn, mini-val | 49,72 / 50,16 |
| v4 Stage 2, test MS-Flip (mIoU / mAP) | 60,57 / 77,38 |
| v5 Stage 2, BN1 sáng / chiều / tối | 60,68 / 65,44 / 43,15 |
| v5 Stage 2, BN1 Flip sáng / chiều / tối | 61,26 / 65,81 / 43,49 |
