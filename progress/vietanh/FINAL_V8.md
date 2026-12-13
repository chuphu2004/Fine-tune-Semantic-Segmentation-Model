# Chốt phương án SegFormer-B0 trên BDD100K

**V4, v5, v6 và v7 dùng chung bộ train Stage 1 `data_final_bn1` gồm 8.017 ảnh** (6.500 ảnh BDD100K gốc + 1.517 ảnh bonus final từ `m33-data-bn-fn1/train`). Bộ bonus final đã qua QC, được nhóm tổng hợp từ các nguồn Việt Anh đã thu thập và thử nghiệm ở v1–v3 cùng các nguồn do các thành viên khác tìm được. Stage 2 của cả bốn phiên bản tiếp tục thích nghi trên 6.500 ảnh BDD100K gốc.

Ưu tiên mIoU 19 lớp BDD100K ở 720p, báo cáo riêng chi phí TTA và khả năng tổng quát trên BN1. [V6](https://www.kaggle.com/code/vietanhngx/train-v6/output) và [v7](https://www.kaggle.com/code/vietanhngx/train-v7/output) có cùng SHA-256 cho từng split minival 500 và test 1.000. Số dưới đây là %, làm tròn sau khi tính. Dấu — là chưa có số trong báo cáo đối chiếu.

| Run | Minival | BDD thường | Flip | MS-Flip | BN1 thường | BN1 Flip |
|---|---:|---:|---:|---:|---:|---:|
| v4 S2 |52,51|59,80|60,11|60,57|56,31|56,93|
| v5 S2 |52,60|59,68|60,03|60,82|56,88|57,29|
| v6 S1 |52,48|59,78|60,06|—|—|—|
| **v6 S2** |52,83|**60,11**|**60,39**|**60,90**|**56,94**|57,24|
| v7 S1 |52,34|59,59|59,86|—|—|—|
| v7 S2 |52,45|59,81|60,17|60,62|56,66|57,00|

## Bài học từ các lần train

- [Lịch sử v0–v5](PROGRESS.md) ghi nhận zero-shot 44,31 → v0 20 epoch 57,34 → v1 adapt 57,96. V2 kết hợp CE+Dice, crop lớp hiếm, cosine và eval 720p đạt 59,25. Nhiều yếu tố cùng đổi nên không quy hết mức tăng cho loss.
- V3 thêm dữ liệu AL/SAM đạt 58,58 → 59,53 sau adapt. V4 dùng 8.017 ảnh đã QC đạt 59,54 → 59,80. V5 EMA + Lovász khi adapt giảm 59,75 → 59,68 nhưng vẫn dẫn BN1 Flip và mAP BDD MS-Flip (77,60 so với 77,35 của v6). Ưu tiên mIoU nên giữ v6.
- V6 và v7 cùng 26 epoch rồi 5 epoch BDD. V6 đạt đỉnh S1 ở epoch 22, v7 ở 25. V7 dùng OHEM ở S1, chậm thêm 726 giây ở S1. Sau adapt, v7 hơn ở wall 2,72 và fence 0,84 điểm nhưng thua rider 1,58, traffic light 1,39, truck 1,29 và motorcycle 1,17. Xem [19 lớp](v6_v7_iou.csv). Chưa có nhiều seed để xác nhận chênh lệch nhỏ.
- V6 adapt tăng 0,33 điểm test, nổi bật ở bus +1,92, rider +1,78 và traffic sign +1,72. Wall giảm 1,33 và bicycle giảm 0,69. Trong pixel wall thật, 19,13% bị gán building và 13,10% thành fence. Truck bị nhầm car 29,41%. Train có IoU 0 và 73,14% pixel bị gán car. Không đổi trọng số theo test hoặc loại lớp train khỏi trung bình.
- Minival v6 S2 đi từ 52,60 → 52,74 → 52,79 → 52,80 → 52,83. Mức tăng cuối nhỏ. V2 S1 từng đạt 54,37 minival nhưng chỉ 59,25 test, nên tăng minival không đảm bảo tăng test. Test đã được xem qua nhiều vòng, cần ghi nhận hạn chế này khi báo cáo.

## Lượt cuối đề xuất

Train lại từ pretrained Cityscapes theo công thức v6, thêm đúng một yếu tố là BLV (Balancing Logit Variation, CVPR 2023). Stage 1 26 epoch trên 8.017 ảnh, Stage 2 5 epoch trên 6.500 ảnh gốc. Lý do và giới hạn kỳ vọng ở [V8_ASSESSMENT.md](V8_ASSESSMENT.md). Phương án fine-tune thêm 3 epoch từ v6 đã bỏ.

Tải `m33-vanh-code.zip` mới lên Kaggle Dataset, import [notebook v8](../../notebooks/kaggle_train_v8_final.ipynb), gắn BDD100K và `m33-data-bn-fn1`, bật GPU T4 và Internet, rồi Save & Run All. Notebook ghi `selection.json` theo minival trước khi chấm test. V8 không vượt v6 S2 (0,5282828116757159) thì giữ v6.

**Cập nhật 13/12: đã chạy xong.** V8 Stage 1 đạt mini-val 53,25% (Stage 2: 53,23%), vượt mốc v6 S2 nên `results/v8/m33/selection.json` ghi V8 Stage 1. Trên test BDD, V8 Stage 1 đạt 59,26% (MS-Flip 60,22%), thấp hơn v6 S2 60,11% (MS-Flip 60,90%). Xem [SUMMARY.md](SUMMARY.md).

Hai ZIP gốc nằm tại results/v6_full.zip và results/v7_full.zip trên máy. Trong results/v6/m33 và results/v7/m33 đã tách best.pt cả hai giai đoạn, config, log, metrics và bảng nhầm lẫn. ZIP và checkpoint bị loại khỏi Git theo .gitignore.
