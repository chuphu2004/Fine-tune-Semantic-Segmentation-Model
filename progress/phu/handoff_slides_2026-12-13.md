# Handoff làm slide: kết quả fine-tune SegFormer với dữ liệu của team (2026-12-13)

Người viết: Chu Thiên Phú (nhánh `phu`). Tài liệu này dành cho người làm slide. Mọi số liệu bên dưới đều có trong file báo cáo tương tác **`progress/phu/model_report_2026-12-13.html`**: mở bằng trình duyệt, không cần mạng, rê chuột lên biểu đồ để xem số. Nên chụp màn hình biểu đồ từ file này để đưa vào slide.

Đơn vị là mIoU (%) trên 19 lớp Cityscapes, trừ khi ghi khác.

## 1. Thông điệp chính

1. **Model chốt: SegFormer-B2 + dữ liệu bonus của team + 380 ảnh đêm thật** (`segformer_b2__gpu_12g__PHUBNREAL`, seed 42).
   - BDD test 63.11 (có TTA: 64.03).
   - bonus_test 64.32.
   - Gộp hai bộ test: 65.50.
   - Tốc độ 45 ms/ảnh trên RTX 3060.
2. **Ảnh đêm thật là thay đổi có ích nhất.** Ca tối tăng 3.9 điểm, riêng ảnh đêm ACDC tăng 6.4 điểm, và mức tăng này vượt xa nhiễu.
3. **Ảnh tổng hợp do AI sinh chỉ giúp model làm tốt trên chính ảnh tổng hợp**, không giúp trên ảnh thật.
4. **Kết quả một lần train dao động khoảng ±1 mIoU.** Khi train lại cùng công thức với 3 seed khác nhau, BDD test đạt 62.24 ± 0.87. Vì vậy chênh lệch dưới khoảng 2 điểm giữa hai lần chạy đơn lẻ không đủ để kết luận.

## 2. Bối cảnh (slide mở đầu)

- **Bài toán**: semantic segmentation cho ảnh xe tự lái, 19 lớp theo chuẩn Cityscapes. Điểm yếu cần cải thiện là ảnh ban đêm và xe hai bánh.
- **Dữ liệu**:
  - BDD100K seg 10k: train 6500, minival 500 (để chọn model), test 1000.
  - Dữ liệu bonus của team đã qua QC (`data_bn_fn1/`): train 1517, val 217, test 996, chia theo ca sáng/chiều/tối.
  - Thêm 380 ảnh đêm thật (NightCity, ACDC, IDD-AW). Các ảnh này được lọc để không trùng recording hay thành phố với val/test, tránh rò dữ liệu.
- **Model**: SegFormer-B2 (27.4M tham số), khởi tạo từ weights Cityscapes.
- **Cấu hình train**:
  - loss OHEM, AdamW lr 6e-5 (head ×10), warmup 1500 iter;
  - 20 000 iter, batch hiệu dụng 8;
  - crop 512×1024, bf16, RTX 3060 12 GB, khoảng 4.3 giờ mỗi lần train.
- **Quy tắc chọn model**: trung bình mIoU của BDD minival và bonus_val. Không bao giờ chọn trên test.

## 3. Kết quả chính (bảng "hành trình")

| Bước | Model | BDD test | BDD test + TTA | bonus_test | Gộp test |
|---|---|---|---|---|---|
| 0 | B1 zero-shot (chỉ weights Cityscapes) | 46.77 | — | 47.62 | 47.85 |
| 0 | B2 zero-shot | 50.48 | — | 51.27 | 51.72 |
| 1 | B1 fine-tune trên BDD | 60.66 | 61.59 | 53.36 | 56.85 |
| 2 | B2 fine-tune trên BDD (`PHU`) | 63.27 | 64.10 | 58.06 | 60.84 |
| 3 | B2 + 1517 ảnh bonus (`PHUBN1OH`) | 62.35 | 63.38 | 61.78 | 63.66 |
| 4 | **B2 + bonus + 380 ảnh đêm thật (`PHUBNREAL`) ★** | **63.11** | **64.03** | **64.32** | **65.50** |
| 4' | Cùng công thức REAL, trung bình 3 seed ± độ lệch | 62.24 ± 0.87 | 63.09 ± 0.90 | 63.02 ± 1.16 | 64.41 ± 1.01 |
| 5 | Ensemble 3 seed REAL | 63.48 | — | 64.50 | 65.73 |

Ghi chú cho bảng:
- **Gộp test** = BDD test + bonus_test (1996 ảnh). Cách tính: cộng ma trận nhầm lẫn của hai bộ rồi mới tính IoU.
- **TTA** = lật ngang ảnh rồi lấy trung bình hai lần dự đoán.
- Seed 42 là seed tốt nhất trong 3 seed. Trên dữ liệu mới nên kỳ vọng khoảng mức trung bình (BDD test khoảng 62.2).
- Lên slide nên ghi cả hai con số: "checkpoint chọn 63.1, công thức 62.2 ± 0.9".

## 4. Theo ca trên bonus_test (mỗi ca 332 ảnh)

| Ca | B2 PHU (chỉ BDD) | REAL, trung bình 3 seed | REAL seed 42 |
|---|---|---|---|
| Sáng | 61.45 | 65.56 ± 0.98 | 66.68 |
| Chiều | 63.93 | 68.99 ± 1.13 | 70.28 |
| Tối | 48.55 | 53.61 ± 1.49 | 55.08 |
| ↳ ảnh đêm ACDC (152 ảnh) | 46.64 | 52.34 ± 0.75 | 53.12 |
| ↳ ảnh đêm NightCity (34 ảnh) | 48.48 | 49.79 ± 3.25 | 52.63 |
| BDD test tối (42 ảnh, độ sáng < 60) | 43.20 | 42.49 ± 1.07 | 43.72 |

- Ban ngày tăng khoảng 4–5 điểm, chủ yếu nhờ dữ liệu bonus.
- Ban đêm tăng khoảng 5 điểm, chủ yếu nhờ ảnh đêm thật. So với model chỉ thêm bonus (`PHUBN1OH`, ca tối 49.7, ACDC đêm 45.9), riêng 380 ảnh đêm thật đóng góp +3.9 cho ca tối và +6.4 cho ACDC đêm.
- Ban đêm vẫn kém ban ngày khoảng 12–15 điểm.
- NightCity chỉ có 34 ảnh nên dao động rất mạnh (±3.3).
- Ảnh tối của BDD hầu như không đổi.
- Trong file HTML: phần "Theo ca" (chọn tập test hoặc validation) và "Theo ca và nguồn ảnh" (chọn ca để xem từng nguồn).

## 5. Theo lớp (gộp test, B2 PHU → trung bình 3 seed REAL)

Các lớp tăng rõ, vượt 2 lần độ lệch giữa các seed:

| Lớp | Thay đổi |
|---|---|
| train | 45.8 → 68.3 (+22.4) |
| motorcycle | 48.5 → 57.8 (+9.3) |
| rider | 50.7 → 59.2 (+8.4) |
| traffic sign | 38.1 → 46.0 (+7.9) |
| bicycle | 53.0 → 59.1 (+6.0) |
| sidewalk | 59.6 → 64.5 (+4.9) |
| person | 50.2 → 55.1 (+4.8) |
| traffic light | 55.2 → 57.1 (+1.9) |

Cần nói thật:
- **truck** giảm 56.3 → 52.1 (−4.1), nhưng giữa các seed lệch ±3.4 nên chưa chắc.
- **Riêng trên BDD test**:
  - fence −3.6, là mức giảm chắc chắn.
  - wall −4.4 và traffic sign −4.9, nhưng các seed lệch nhiều nên chưa chắc.
  - Đổi lại bicycle +3.7.
- Lớp `train` trên BDD test luôn bằng 0 vì có rất ít pixel. Phải gộp với bonus thì mới đo được lớp này.

Trong file HTML: phần "IoU từng lớp" có chọn tập (gồm cả gộp test và gộp val) và chế độ "Chênh lệch so với B2 PHU".

## 6. Thử nghiệm và kết luận (slide "cái gì giúp, cái gì không")

| Thử nghiệm | Kết quả (mIoU) | Kết luận |
|---|---|---|
| B1 → B2 (model lớn hơn) | BDD test +2.6, bonus_test +4.7 | **Giúp rõ** |
| Thêm 1517 ảnh bonus | bonus_test +3.7, BDD test −0.9 | Giúp trên dữ liệu team. BDD giảm nhẹ, chưa chắc |
| Thêm 380 ảnh đêm thật | ca tối +3.9, ACDC đêm +6.4 | **Giúp rõ, vượt nhiễu** |
| Loss OHEM thay cho CE | BDD test +0.4 | Trong mức nhiễu |
| Trọng số lớp (B1 đầy đủ, B2 dạng căn bậc hai) | −2.0 / −0.4 | Không giúp. Recall lớp yếu tăng 5–12 điểm nhưng precision giảm |
| Train dài gấp đôi (40k iter, B1) | −0.1 | Không giúp |
| Ảnh 720 px (B1) | test +0.2, minival −0.4 | Trong nhiễu, chậm hơn 1.7 lần |
| Bỏ 372 ảnh Mapillary | BDD +1.0, bonus −1.9 | Đánh đổi do quy ước nhãn biển báo (xem mục 8) |
| Đặt nhãn biển báo của Mapillary thành ignore | precision lớp sign trên BDD 74 → 81, mIoU không đổi | Trong nhiễu |
| Bỏ 1046 ảnh tổng hợp AI | ảnh thật 65.5 (không giảm), ảnh AI của val 46.5 so với 52.4 | **Ảnh tổng hợp chỉ giúp trên ảnh tổng hợp** |
| Ensemble PHU + REAL | BDD +0.7, bonus −2.9 so với REAL | Không dùng |
| Ensemble 3 seed REAL | BDD +1.2, bonus +1.5 so với trung bình một model | Có giúp, nhưng suy luận chậm gấp 3 |

## 7. Độ tin cậy (nên có một slide riêng)

- Cùng công thức REAL, chỉ đổi seed (42, 2, 3):
  - BDD test 61.37–63.11, độ lệch 0.87;
  - bonus_test 62.07–64.32, độ lệch 1.16.
  - Theo từng lớp, độ lệch trung bình 1.1 (BDD test) và 1.7 (bonus_test), lớn nhất 4.6.
- Một nguyên nhân là `best.pt` được chọn theo minival (500 ảnh). Đường minival gần như phẳng từ iter 10k trở đi, nên seed 2 và seed 3 chọn trúng checkpoint ở iter 10k và 8k, khi model còn chưa train đủ.
- Hệ quả: mọi so sánh dựa trên một lần chạy mà lệch dưới khoảng 2 điểm thì chỉ là xu hướng, không phải kết luận.

## 8. Phát hiện về dữ liệu (cho team)

- **bonus_test không chứa ảnh nào của BDD test**: không trùng tên, không trùng nội dung (sha256).
- **Có 108 ảnh phu_dark/phu_night trong bonus_test được vẽ lại từ ảnh BDD train**, mask gốc cũng lấy từ BDD train. Điểm trên 108 ảnh này bị lạc quan; nên bỏ chúng khỏi bonus_test.
- **bonus_val có 68% ảnh AI (147/217), và toàn bộ ảnh ca tối là ảnh AI.** Vì vậy quy tắc chọn model đang thiên về model học nhiều ảnh tổng hợp, và việc chọn model không nhìn thấy ảnh đêm thật.
- **Nhãn biển báo của Mapillary dày hơn BDD**: Mapillary gán cả mặt sau và khung biển. Hai quy ước này mâu thuẫn trong cả train lẫn test.
- **GT của bộ m33 được làm từ dự đoán của B2 PHU**, nên điểm trên m33 thiên vị PHU (70.8 so với khoảng 61 của các model khác).

## 9. Tốc độ

| Model | Tham số | ms/ảnh (FPS) | Có TTA | Train |
|---|---|---|---|---|
| SegFormer-B1 | 13.7M | 21 (47) | 41 ms | 2.0 h |
| **SegFormer-B2 (model chốt)** | 27.4M | **45 (22)** | 84 ms | 4.3 h |

- Đo trên RTX 3060, batch 1, bf16, ảnh vào 512×910, kết quả upsample về 720×1280.
- File `best.pt` nặng 104.5 MB.
- Các lần train B2 đo được 45–55 ms là do sai số đo; chúng cùng kiến trúc.

## 10. Gợi ý bố cục slide và hình nên dùng

1. **Bài toán và dữ liệu**: mục 2. Có thể chụp ví dụ ảnh từ `data_bn_fn1/`.
2. **Model và cách train**: mục 2.
3. **Hành trình kết quả**: bảng mục 3, hoặc chụp biểu đồ "BDD test, mọi model" và "Model B2: tập chọn model và tập test" trong file HTML.
4. **Ví dụ trước/sau trên BDD**: `results/compare/compare_*.png`, mỗi hình gồm ảnh, GT, B2 zero-shot, B2 PHU, B2 REAL. Kèm `results/compare/per_class_compare.png` và `results/compare/leaderboard.png`.
5. **Theo ca**: mục 4, chụp phần "Theo ca" trong HTML.
6. **Ban đêm**: `results/compare_night/best*.png` (6 ảnh PHU so với REAL tăng nhiều nhất) và `worst*.png` (2 ảnh giảm nhiều nhất).
   - Cần ghi rõ đây là ảnh được chọn theo mức thay đổi.
   - Toàn bộ 182 ảnh đêm thật: 127 ảnh tốt lên, mIoU trung bình theo ảnh 38.7 → 42.1.
7. **Theo lớp**: mục 5, chụp heatmap "IoU từng lớp" (chọn "Gộp test", chế độ chênh lệch). Ma trận nhầm lẫn của model chốt: `results/segformer_b2__gpu_12g__PHUBNREAL/vis/confusion_test.png`.
8. **Cái gì giúp, cái gì không**: bảng mục 6.
9. **Độ tin cậy**: mục 7.
10. **Phát hiện về dữ liệu**: mục 8.
11. **Tốc độ**: mục 9, chụp biểu đồ "Tốc độ và độ chính xác" trong HTML.
12. **Hướng tiếp theo**: mục 11.

## 11. Hướng tiếp theo

1. **Thêm ảnh đêm thật**, vì đây là thay đổi có ích nhất. Còn 818 ảnh đêm thật đang bị loại do cùng nhóm với ảnh val/test; muốn dùng phải chia lại split theo nhóm recording và thành phố. Đồng thời đưa ảnh đêm thật vào bonus_val.
2. **Sửa bộ đánh giá**:
   - bỏ 108 ảnh bị rò khỏi bonus_test;
   - thống nhất quy ước nhãn biển báo giữa Mapillary và BDD;
   - chọn checkpoint ở iter cuối hoặc dùng tập val lớn hơn, vì minival 500 ảnh quá nhiễu.
3. **Mọi so sánh sau này chạy ít nhất 2 seed.**
4. **Dừng**: trọng số lớp, đổi loss, train dài hơn, sinh thêm ảnh tổng hợp.
5. **Nếu cần thêm điểm ngay**: ensemble 3 seed (+1.2 trên BDD) nhưng chậm gấp 3.

## 12. File liên quan

| File | Nội dung |
|---|---|
| `progress/phu/model_report_2026-12-13.html` | Báo cáo tương tác, chứa toàn bộ số liệu ở trên |
| `progress/phu/PROGRESS.md` (mục 2026-12-12, 2026-12-13) | Nhật ký và kết luận |
| `progress/phu/runs/<run>.md` | Báo cáo chi tiết từng lần train: cấu hình, mọi chỉ số, ma trận nhầm lẫn, đường PR |
| `results/leaderboard.csv` | Bảng tổng của mọi lần train |
| `results/<run>/metrics_*.json` | Số liệu gốc |
| `results/compare_night/`, `results/compare/`, `results/<run>/vis/` | Hình minh hoạ |

Tên run đầy đủ có tiền tố `segformer_b2__gpu_12g__`, ví dụ `segformer_b2__gpu_12g__PHUBNREAL`. Seed 2 và 3 là `...PHUBNREALS2` và `...PHUBNREALS3`, ensemble là `ensemble__b2_real_seeds`.
