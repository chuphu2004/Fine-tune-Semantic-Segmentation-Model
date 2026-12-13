# Báo cáo giải pháp Fine-tune Model `SegFormer-B0` (Nguyễn Việt Anh · Nhánh `vanh`)

**V4, v5, v6 và v7 dùng chung bộ train Stage 1 `data_final_bn1` gồm 8.017 ảnh** (6.500 ảnh BDD100K gốc + 1.517 ảnh bonus final từ `m33-data-bn-fn1/train`). Bộ bonus final đã qua QC, được nhóm tổng hợp từ các nguồn Việt Anh đã thu thập và thử nghiệm ở v1–v3 cùng các nguồn do các thành viên khác tìm được. Stage 2 của cả bốn phiên bản tiếp tục thích nghi trên 6.500 ảnh BDD100K gốc.

> Tài liệu tổng hợp đầy đủ các giải pháp kỹ thuật, lý do lựa chọn, kết quả thực đo và bài học rút ra qua từng phiên bản fine-tune **`SegFormer-B0`** (`3,72M` tham số, `14,3 MB`, `nvidia/segformer-b0-finetuned-cityscapes-1024-1024`) để đưa vào phần report riêng của model.

---

## 1. Bảng tổng hợp các giải pháp fine-tune đã áp dụng

| Nhóm giải pháp | Phiên bản áp dụng | Mô tả kỹ thuật & Lý do áp dụng | Kết quả thực chứng |
|---|---|---|---|
| **1. `light_crop` & `Rare-crop` ưu tiên lớp yếu** | `v0` (20e), `v2`–`v6` | Khi random crop `640×640`, thay vì cắt ngẫu nhiên dễ mất vật thể nhỏ, ưu tiên đặt cửa sổ crop chứa pixel các lớp yếu/nhỏ (`wall`, `truck`, `rider`, `bicycle`, `motorcycle`, `pole`, `traffic light`, `traffic sign`, `terrain`). Ở `v5`/`v6` bỏ ưu tiên `train` (edge case) để dồn ngân sách crop cho các lớp có thể cải thiện. | Kéo mạnh nhóm lớp nhỏ/yếu so với zero-shot: `pole` `+16,52`, `traffic light` `+21,30`, `traffic sign` `+17,29`, `bicycle` `+22,52` (ở `v5`). |
| **2. Hàm loss `0.75 CE + 0.25 Soft Dice` (chỉ tính lớp có mặt)** | `v2`–`v6` | Soft Dice tính trên các lớp thực sự xuất hiện trong batch giúp cân bằng pixel lớp nhỏ với nền lớn (`road`, `sky`, `building`) mà không đè âm lớp hiếm vắng mặt. | Góp phần nhảy từ `57,96%` (`v1` CE thuần) lên `59,25%–59,80%` (`v2`/`v4`). |
| **3. Tối ưu Optimizer & `Cosine` LR (`head_lr_mult = 4`)** | `v2`–`v7` | Giảm `head_lr_mult` từ `10` xuống `4` (`backbone lr = 6e-5`, `head lr = 2.4e-4`) kết hợp lịch `Cosine` (`warmup 1000`, `min_lr_ratio 0.05`) để giữ trọn tri thức pretrained 19 lớp Cityscapes ở giai đoạn đầu và hạ mượt ở cuối chu kỳ. | Giảm dao động cuối chu kỳ train, tăng độ ổn định của các lớp hiếm. |
| **4. Giảm lệch độ phân giải Train/Eval (`base_short = 720`, crop `640×640`)** | `v5`–`v7` | Eval chạy ở `720×1280`; nâng `base_short` khi train từ `640` lên `720` (FixRes) để kích thước vật thể mảnh (`pole`, `traffic sign`, `wall`) khi train khớp với khi test. | Ở `v5`, `pole` tăng `49,10% → 49,95%` (MS-TTA `52,11%`), `traffic light` tăng `53,87% → 55,55%`, `wall` tăng `35,30% → 36,41%`. |
| **5. Huấn luyện 2 giai đoạn (`Stage 1` mở rộng → `Stage 2` Domain Adaptation)** | `v1`–`v7` | **Stage 1** dùng dữ liệu mở rộng theo từng phiên bản. Từ v4 đến v7, nhóm dùng chung 8.017 ảnh như mô tả ở đầu báo cáo. **Stage 2** fine-tune tiếp ở LR thấp (`1.5e-5`) trên `6.500` ảnh BDD100K gốc để kéo phân bố dự đoán khớp lại với miền đích BDD100K. | Ở `v4`, Stage 2 kéo `test mIoU` từ `59,54% → 59,80%` (`60,11%` TTA). Ca tối vẫn là nhóm khó nhất trên BN1. Chưa có đối chứng để quy nguyên nhân cho Stage 2. |
| **6. `EMA` trọng số (`decay = 0.999`)** | `v5`–`v7` | Duy trì bản trung bình trượt hàm mũ (Exponential Moving Average) của trọng số model để làm mượt nhiễu tối ưu ở các epoch cuối; dùng bản EMA để chấm `minival` và lưu `best.pt` (SegFormer dùng LayerNorm nên không cần tính lại BN stats). | Làm mượt `minival` (`52,51% → 52,60%`), đẩy kỷ lục `bn1/test` lên `57,29%` và BDD100K MS-TTA lên `60,82%`. |
| **7. Thử nghiệm `CE + Lovász-Softmax` ở Stage 2** | `v5` (đã đối chứng) | Thử `0.5 CE + 0.5 Lovász-Softmax` trong 4 epoch Stage 2 để tối ưu trực tiếp Jaccard/IoU ở biên. | **Bài học thực nghiệm:** giúp `wall` (`36,41%`), `truck` (`46,83%`), `pole` (`49,95%`) tăng, nhưng Jaccard theo micro-batch nhỏ (`batch=4`) làm tụt `bicycle` (`57,80% → 53,28%`) và `rider` (`48,45% → 45,61%`). → Đã loại bỏ ở `v6` (quay lại `CE+Dice`). |
| **8. `OHEM Cross-Entropy` (`thresh=0.7`, `min_kept=100k`)** | `v7` (Stage 1) | Online Hard Example Mining: dồn gradient vào các pixel khó (confidence `< 0.7`, giữ tối thiểu `100.000` pixel/batch) để đánh thẳng vào 3 cặp nhầm lớn nhất trên Confusion Matrix (`truck→car 29%`, `wall→building 17%`, `pole→building 17%`). | Trên BDD100K, v7 đạt 59,59% ở Stage 1 và 59,81% sau adapt, thấp hơn v6 (59,78% và 60,11%). |
| **9. Đánh giá TTA (`Flip TTA` & `Multi-scale Flip TTA`) + Chẩn đoán Confusion Matrix** | `v0`–`v7` | Trung bình xác suất softmax qua ảnh gốc + ảnh lật ngang (`Flip TTA`) và qua 4 tỉ lệ `[0.75, 1.0, 1.25, 1.5]` (`MS-Flip TTA`). Dùng Confusion Matrix 19×19 và tách riêng 3 ca (`sang`/`chieu`/`toi`) để định hướng vòng cải tiến tiếp theo. | `v5`: plain `59,68%` → Flip TTA `60,03%` → **MS-Flip TTA `60,82%`** (`77,60%` mAP). |

### Giải thích thêm: Đánh giá TTA (Test-Time Augmentation) là gì?
- **Khái niệm:** **TTA** là kỹ thuật tăng cường dữ liệu ngay ở bước suy luận/đánh giá (inference) mà **không cần train lại model**. Thay vì chỉ đưa ảnh gốc vào model 1 lần, ảnh được biến đổi thành nhiều góc nhìn khác nhau, chạy qua model để lấy bản đồ xác suất (`softmax`), biến đổi ngược về khung gốc rồi **tính trung bình xác suất** trước khi `argmax` ra nhãn cuối cùng — giúp giảm nhiễu ở biên vật thể và nhận diện tốt hơn các vật thể nhỏ/xa.
- **2 mức TTA đã dùng trong báo cáo:**
  1. **`Flip TTA` (2 lượt suy luận/ảnh):** chạy ảnh gốc + ảnh lật ngang (horizontal flip), lật ngược xác suất lại rồi lấy trung bình. Trên `Tesla T4` (`720×1280`), thời gian tăng từ `~56–57 ms` (`~17,5 FPS`) lên `~114 ms` (`~8,7 FPS`), đổi lại mIoU tăng ổn định thêm **`+0,30` đến `+0,41` điểm %** (`v4`: `59,80% → 60,11%`, `v5`: `59,68% → 60,03%`, `bn1/test`: `56,88% → 57,29%`).
  2. **`Multi-scale Flip TTA` / `MS-Flip TTA` (8 lượt suy luận/ảnh):** kết hợp lật ngang trên 4 tỉ lệ ảnh `[0.75, 1.0, 1.25, 1.5]`. Phóng to (`1.25`, `1.5`) giúp soi rõ vật thể mảnh (`pole` tăng mạnh lên `52,11%`), còn thu nhỏ (`0.75`) giúp giữ ngữ cảnh rộng cho lớp lớn (`wall`, `truck`). Chỉ dùng khi đánh giá/báo cáo độ chính xác trần (không dùng cho realtime vì chậm gấp ~8 lần), kéo mIoU BDD100K của `v5` lên **`60,82%`** (`77,60%` mAP).

---

## 2. Kết quả tiến triển thực đo qua các mốc (`SegFormer-B0`)

### A. Trên tập `test` BDD100K gốc (1.000 ảnh)
- **Zero-shot Cityscapes:** `44,31%` mIoU · `59,35%` mAP (`20,35 ms` / `49,14 FPS` ở `512×910`).
- **`data_v0` (20e `light_crop`):** `57,34%` mIoU (`57,88%` TTA) · `73,95%` mAP.
- **`data_v1` + Adapt 4e:** `57,96%` mIoU (`59,17%` TTA) · `74,63%` mAP.
- **`data_v2` (9.229 ảnh) + Adapt 10e:** `59,53%` mIoU (`60,10%` TTA) · `76,36%` mAP.
- **`v4` (`data_final_bn1`, 8.017 ảnh) + Adapt 10e:** **`59,80%`** mIoU (`60,11%` TTA · `60,57%` MS-TTA) · `76,10%` mAP (`56,31 ms` / `17,76 FPS`, `0,76 GB` VRAM ở `720×1280`).
- **`v5` (EMA + Rare720 + 26e + 4e Lovász):** `59,68%` mIoU (`59,75%` ở Stage 1 · `60,03%` TTA · **`60,82%` MS-Flip TTA** · **`77,60%` mAP**).

### B. Trên bộ test mở rộng của nhóm `m33-data-bn-fn1/test` (996 ảnh = 332 sáng + 332 chiều + 332 tối)
- **`v4` Stage 2:** `56,31%` mIoU (`56,93%` Flip TTA).
- **`v5` Stage 2:** **`56,88%`** mIoU (**`57,29%` Flip TTA**, `77,08%` mAP).
  - Tách riêng từng ca (`v5`, Flip TTA):
    - **Ca `sang` (332 ảnh):** **`61,26%`** mIoU (`60,68%` plain · `80,62%` mAP)
    - **Ca `chieu` (332 ảnh):** **`65,81%`** mIoU (`65,44%` plain · `84,21%` mAP)
    - **Ca `toi` (332 ảnh):** **`43,49%`** mIoU (`43,15%` plain · `62,49%` mAP)

---

### C. Kết quả sau Stage 2 của v6 và v7

| Run | BDD thường | BDD Flip | BDD MS-Flip | BN1 thường | BN1 Flip | Tối thường | Tối Flip |
|---|---:|---:|---:|---:|---:|---:|---:|
| v6 | 60,11% | 60,39% | 60,90% | 56,94% | 57,24% | 43,54% | 43,61% |
| v7 | 59,81% | 60,17% | 60,62% | 56,66% | 57,00% | 42,94% | 43,09% |

## 3. Lộ trình v8 với dữ liệu đã chốt cùng nhóm

**Giữ nguyên dữ liệu, danh sách ảnh và cách chia tập của v4–v7.** Stage 1 dùng 8.017 ảnh gồm BDD100K và bonus final của nhóm. Stage 2 dùng 6.500 ảnh BDD100K gốc. Các ca sáng, chiều, tối của BN1 chỉ dùng để báo cáo kết quả.

1. Kế thừa checkpoint v6 Stage 2. Giữ nguyên RareCrop, augmentation, CE + Dice và EMA của v6.
2. [Phương án hiện có](FINAL_V8.md) là fine-tune thêm 3 epoch trên đúng split Stage 2 với LR đỉnh 5e-6. So sánh với v6 trên minival trước khi chấm test. Đây là đề xuất chưa chạy.
3. Giữ Knowledge Distillation ở mức ý tưởng cho đến khi có teacher được kiểm chứng trên cùng nhiệm vụ. Notebook hiện tại chưa bật KD.
