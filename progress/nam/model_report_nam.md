# Báo cáo huấn luyện SegMAN-S trên BDD100K và dữ liệu bổ sung

**Lưu Nhật Nam · Nhóm M33 · 13/12/2026**  
Phân đoạn ngữ nghĩa cảnh giao thông · 19 lớp · Google Colab, Tesla T4

## 1. Kết quả chính

Tôi chọn **Run 5, checkpoint epoch 9, suy luận `multi + plain`** theo mIoU trên 717 ảnh mini-val. Mô hình đạt **63,0420% trên mini-val** và **67,9214% trên 1.996 ảnh test QC1211**. Lượt huấn luyện hoàn tất 10 epoch. Checkpoint được chọn ở bước 10.368, sớm hơn mốc kết thúc 11.520 bước.

| Chỉ số (%) | Run 4 | Run 5 | Chênh lệch (điểm %) |
| :--- | ---: | ---: | ---: |
| mIoU mini-val, một ảnh 512 px | 61,9426 | 61,8551 | −0,0875 |
| mIoU mini-val, cấu hình đã chọn | 62,9991 | 63,0420 | +0,0429 |
| mIoU test, cấu hình đã chọn | 67,8396 | 67,9214 | +0,0819 |
| Độ chính xác pixel trên test | 92,8995 | 92,9008 | +0,0013 |
| Recall trung bình 19 lớp trên test (mAcc) | 78,6641 | 78,7189 | +0,0548 |

Run 4 đạt điểm cao hơn khi chỉ dùng một ảnh có cạnh ngắn 512 px. Khi dùng cùng cách suy luận `multi + plain`, Run 4 đạt 62,9952% và Run 5 đạt 63,0420% trên mini-val. Khoảng cách chỉ **0,0468 điểm**. Tôi giữ Run 4 làm mốc đối chiếu vì kết quả rất sát nhau và hai lượt có ưu thế ở các lớp khác nhau.

## 2. Dữ liệu và cách đánh giá

| Dữ liệu QC1211 | Train | Mini-val | Test | Tổng |
| :--- | ---: | ---: | ---: | ---: |
| BDD100K | 6.500 | 500 | 1.000 | 8.000 |
| Synthetic data | 2.716 | 217 | 996 | 3.929 |
| **Toàn bộ** | **9.216** | **717** | **1.996** | **11.929** |

Trong báo cáo này, **Synthetic data** là tên nhóm cho toàn bộ ảnh ngoài BDD100K. Nhóm gồm 999 ảnh PHU biến đổi từ ảnh gốc, 368 ảnh GenAI M33 và 2.562 ảnh từ các nguồn khác, trong đó có ảnh chụp thực. Riêng tập train có thêm 1.321 ảnh chứa người đi xe, 1.175 ảnh chứa xe đạp, 649 ảnh chứa xe máy, 240 ảnh chứa tàu hỏa và 1.833 ảnh chứa đèn giao thông. Một ảnh có thể chứa nhiều lớp.

Tôi dùng mini-val để chọn checkpoint và cấu hình suy luận. Mỗi lần đánh giá gộp số pixel dự đoán đúng, thừa và thiếu của mỗi lớp trên toàn tập, bỏ qua nhãn 255. IoU của một lớp bằng `TP / (TP + FP + FN)`. mIoU là trung bình IoU của 19 lớp.

Bản trước QC có 8.017 ảnh train. Bản QC1211 thêm 1.199 cặp train và thay 152 mask test. Hai bản dùng cùng 717 ảnh và mask mini-val. Khi so sánh điểm test giữa các lượt, tôi chỉ tính chênh lệch trên cùng phiên bản dữ liệu.

## 3. Lịch sử thử nghiệm

Tôi đã hoàn thành **7 lượt fine-tune SegMAN-S**, từ v1 trên BDD100K, một lượt CE trước QC đến Run 1–5 trên QC1211. Ba dòng zero-shot là kết quả đánh giá trọng số Cityscapes trước khi fine-tune. Các cột điểm là mIoU (%). Dấu — cho biết không áp dụng hoặc chưa có số đo cho cấu hình đó.

| Lượt | Dữ liệu | Bước train | Bước tốt nhất | Mini-val gốc | Mini-val tối ưu | Test gốc | Test tối ưu |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero-shot | BDD100K v0 | — | — | 49,3671 | — | 56,1476 | — |
| SegMAN-S v1 | BDD100K v0 | 10500 | 8000 | 57,3375 | — | 64,2534 | — |
| Zero-shot | Trước QC | — | — | 50,9560 | — | 57,8520 | — |
| CE trước QC | Trước QC | 7000 | 7000 | 60,9762 | — | 65,3877 | — |
| Zero-shot | QC1211 | — | — | 50,9600 | — | 57,5500 | — |
| Run 1 | QC1211 | 7000 | 7000 | 59,6965 | 61,5816 | 65,2234 | 67,1385 |
| Run 2 | QC1211 | 8064 | 8064 | 60,8085 | — | — | — |
| Run 3 | QC1211 | 11520 | 9216 | 61,4328 | 62,7019 | — | — |
| Run 4 | QC1211 | 11520 | 11520 | 61,9426 | 62,9991 | — | 67,8396 |
| **Run 5** | QC1211 | 11520 | 10368 | 61,8551 | **63,0420** | — | **67,9214** |

- **BDD100K v0.** Fine-tune toàn bộ mô hình giúp mIoU test tăng 8,11 điểm so với zero-shot trên cùng 1.000 ảnh. Pixel mAP tăng từ 71,17% lên 80,06%.
- **Trước QC và Run 1.** Khi chuyển sang QC1211 và tăng trọng số năm lớp, mIoU gốc trên mini-val giảm từ 60,9762% xuống 59,6965%. Cả tập train và loss đều thay đổi nên chưa thể quy mức giảm cho riêng một yếu tố.
- **Run 2 và Run 3.** Tôi cân lại trọng số lớp ở Run 2. Run 3 tiếp tục từ bước 8.064 của Run 2 với tốc độ học thấp hơn. Điểm gốc tốt nhất tăng từ 60,8085% lên 61,4328%. Điểm tối ưu của Run 3 được đo lại với ảnh 640 px và bản lật ngang khi so sánh các cấu hình ở Run 4.
- **Run 4 và Run 5.** Cả hai cùng bắt đầu từ `best.pt` của Run 3 tại bước 9.216. Run 4 ưu tiên crop chứa lớp khó. Run 5 thử loss kết hợp với thay đổi độ sáng. Điểm test sau tối ưu của Run 5 cao hơn Run 1 **0,78 điểm** trên cùng 1.996 ảnh.

## 4. Tôi đã thay đổi gì khi huấn luyện?

SegMAN-S có khoảng 29,41 triệu tham số. Tôi dùng AdamW, FP16, crop 512 × 512, mỗi lần nạp 2 ảnh và tích lũy gradient 4 lần, tương đương 8 ảnh cho một bước cập nhật. Trên QC1211, một epoch tương ứng 1.152 bước.

| Lượt | Khởi tạo | LR cơ sở | Hệ số LR đầu phân đoạn | Warm-up (bước) | Seed | Thay đổi chính |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| v1 | Cityscapes | 6e−5 | 10 | 1.500 | 42 | Cross-entropy (CE) trên BDD100K |
| CE trước QC | Cityscapes | 6e−5 | 10 | 1.500 | 42 | Bổ sung 1.517 ảnh train |
| Run 1 | Cityscapes | 6e−5 | 10 | 1.500 | 42 | CE có trọng số cho 5 lớp |
| Run 2 | Cityscapes | 6e−5 | 10 | 1.152 | 42 | Điều chỉnh trọng số, train 7 epoch |
| Run 3 | Run 2, bước 8.064 | 1,5e−5 | 4 | 576 | 43 | Giảm LR và train tiếp 10 epoch |
| Run 4 | Run 3, bước 9.216 | 7,5e−6 | 3 | 288 | 44 | CE có trọng số, ưu tiên crop lớp khó |
| Run 5 | Run 3, bước 9.216 | 7,5e−6 | 3 | 288 | 44 | 80% CE có trọng số + 20% soft Dice, crop ngẫu nhiên và gamma |

### Xử lý dữ liệu ở hai lượt cuối

- **Chung cho Run 4 và Run 5.** Hai mã `4bad37dd-ae730001` và `4bad37dd-d3870001` trỏ đến cùng một ảnh train. Bộ nạp gộp hai mask, bỏ qua 3.979 pixel mâu thuẫn và giữ nguyên tệp gốc. Không thay đổi tập mini-val hoặc test.
- **Run 4.** Khi ảnh đủ điều kiện, bộ nạp ưu tiên vùng có lớp khó với xác suất 30%. Tôi dùng CE có trọng số để tăng mức phạt đối với các lớp ít pixel.
- **Run 5.** Tôi dùng crop ngẫu nhiên. Với xác suất 35%, ảnh được biến đổi gamma trong khoảng 0,72–1,45. Soft Dice chỉ tính trên các lớp có mặt trong nhóm ảnh của lần tính loss. Cấu hình dùng weight decay 0,01 và giới hạn chuẩn gradient ở 1,0. Khi đánh giá, tôi tắt biến đổi gamma.

### Trọng số lớp dùng trong CE

| Lớp | Run 1 | Run 2 | Run 3 | Run 4 và 5 |
| :--- | ---: | ---: | ---: | ---: |
| `road` | 1,00 | 1,00 | 1,00 | 1,00 |
| `sidewalk` | 1,00 | 1,00 | 1,10 | 1,10 |
| `building` | 1,00 | 1,00 | 1,00 | 1,00 |
| `wall` | 1,00 | 1,15 | 1,00 | 1,00 |
| `fence` | 1,00 | 1,00 | 1,00 | 1,00 |
| `pole` | 1,00 | 1,50 | 1,75 | 1,75 |
| `traffic light` | 2,50 | 2,50 | 2,75 | 2,75 |
| `traffic sign` | 1,00 | 1,50 | 1,80 | 1,80 |
| `vegetation` | 1,00 | 1,00 | 1,00 | 1,00 |
| `terrain` | 1,00 | 1,15 | 1,30 | 1,30 |
| `sky` | 1,00 | 1,00 | 1,00 | 1,00 |
| `person` | 1,00 | 1,00 | 1,10 | 1,20 |
| `rider` | 2,00 | 1,50 | 1,25 | 1,25 |
| `car` | 1,00 | 1,00 | 1,00 | 1,00 |
| `truck` | 1,00 | 1,00 | 1,10 | 1,10 |
| `bus` | 1,00 | 1,00 | 1,15 | 1,20 |
| `train` | 3,00 | 1,50 | 1,25 | 1,25 |
| `motorcycle` | 1,50 | 1,50 | 1,35 | 1,35 |
| `bicycle` | 2,00 | 1,25 | 1,10 | 1,10 |

Các trọng số trên tác động đến quá trình học. Hệ số hiệu chỉnh lúc suy luận được chọn riêng trên mini-val.

## 5. Chọn checkpoint và cấu hình suy luận

### Diễn biến mIoU gốc trên mini-val (%)

| Epoch | Bước | Run 2 | Run 3 | Run 4 | Run 5 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1152 | 57,03 | 60,89 | 61,60 | 61,45 |
| 2 | 2304 | 58,31 | 61,36 | 61,66 | 61,72 |
| 3 | 3456 | 60,22 | 61,11 | 61,26 | 61,47 |
| 4 | 4608 | 60,37 | 61,26 | 61,61 | 61,70 |
| 5 | 5760 | 60,62 | 61,13 | 61,74 | 61,81 |
| 6 | 6912 | 60,49 | 61,36 | 61,57 | 61,76 |
| 7 | 8064 | 60,81 | 61,37 | 61,48 | 61,69 |
| 8 | 9216 | — | 61,43 | 61,55 | 61,61 |
| 9 | 10368 | — | 61,26 | 61,75 | **61,86** |
| 10 | 11520 | — | 61,11 | 61,94 | 61,62 |

Run 3 đạt đỉnh ở epoch 8 rồi giảm còn 61,11% ở epoch 10. Run 4 đạt đỉnh ở epoch 10. Run 5 đạt 61,8551% ở epoch 9 và giảm còn 61,6245% ở epoch 10. Vì vậy tôi dùng `best.pt` của epoch 9 để chấm, giữ `last.pt` làm mốc tiếp tục huấn luyện. Tệp `training_complete.json` xác nhận đã chạy đủ 11.520 bước.

### Tối ưu suy luận

Ở mỗi lượt cuối, tôi so sánh checkpoint mới và Run 3 với ba cách xử lý ảnh và ba bộ hệ số. Có 18 tổ hợp cho mỗi lần chọn. So với Run 3 gốc được chấm lại, mỗi lớp được phép giảm tối đa 1,5 điểm và mIoU tối giảm tối đa 0,5 điểm. Trong các phương án đạt điều kiện, tôi chọn mIoU mini-val cao nhất và lưu `inference.json` trước khi đánh giá test.

| Cấu hình | Cách tính | Mini-val Run 4 | Mini-val Run 5 |
| :--- | :--- | ---: | ---: |
| Gốc | Cạnh ngắn 512 px, một lượt dự đoán | 61,9426% | 61,8551% |
| `multi + plain` | Trung bình logits ở 512 và 640 px cùng hai bản lật ngang | 62,9952% | **63,0420%** |
| `multi + detail` | Hiệu chỉnh logits theo lớp sau khi lấy trung bình | **62,9991%** | — |

Run 4 dùng hệ số 1,18 cho cột và đèn giao thông, 1,22 cho biển báo, 1,10 cho địa hình và 1,08 cho người đi bộ. Run 5 dùng trực tiếp logits trung bình của bốn lần dự đoán. So với điểm gốc, cấu hình này tăng **1,1869 điểm** trên mini-val Run 5. Chưa có kết quả test một ảnh của Run 5 để tách riêng mức tăng do suy luận trên test.

## 6. mIoU theo buổi

| Tập và mô hình | Chung (%) | Sáng (%) | Chiều (%) | Tối (%) |
| :--- | ---: | ---: | ---: | ---: |
| Mini-val · số ảnh | 717 | 51 | 23 | 143 |
| Mini-val · Run 4 | 62,9991 | 64,5362 | 66,1310 | 52,7867 |
| Mini-val · Run 5 | 63,0420 | 65,1324 | 66,6312 | 52,4439 |
| Test · số ảnh | 1.996 | 332 | 332 | 332 |
| Test · Run 4 | 67,8396 | 69,1512 | 71,9815 | 57,6564 |
| Test · Run 5 | 67,9214 | 68,8991 | 72,2116 | 57,7346 |
| Test · chênh lệch (điểm %) | +0,0819 | −0,2521 | +0,2301 | +0,0782 |

Cột chung tính trên toàn bộ ảnh của từng tập. Ba cột theo buổi chỉ dùng 217 ảnh bổ sung của mini-val hoặc 996 ảnh bổ sung của test. Vì vậy, trung bình cộng ba cột không cho ra mIoU chung. Cả hai lượt dùng cấu hình suy luận đã chọn riêng trên mini-val.

Run 5 đạt điểm cao nhất vào buổi chiều. Buổi tối thấp hơn buổi chiều **14,48 điểm** trên test. Mức giảm rõ ở xe đạp (75,43% xuống 42,89%), đèn giao thông (68,90% xuống 45,56%) và người đi xe (75,04% xuống 52,19%). Các nhóm ảnh có thành phần cảnh và nguồn khác nhau nên chưa thể quy toàn bộ chênh lệch cho ánh sáng.

## 7. IoU từng lớp trên QC1211

Hai cột mini-val và hai cột test dùng cấu hình đã chọn của mỗi lượt. Cột Δ lấy test Run 5 trừ test Run 4 theo điểm phần trăm. Ba cột cuối là IoU test của Run 5 theo buổi. Các chênh lệch được tính trước khi làm tròn.

| Lớp | Val R4 | Val R5 | Test R4 | Test R5 | Δ test | Sáng | Chiều | Tối |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `road` | 92,05 | 92,00 | 94,64 | 94,62 | −0,01 | 93,62 | 93,97 | 93,12 |
| `sidewalk` | 59,21 | 59,86 | 67,15 | 67,58 | +0,43 | 67,29 | 66,31 | 63,80 |
| `building` | 82,01 | 81,95 | 85,69 | 85,85 | +0,15 | 87,72 | 87,45 | 78,31 |
| `wall` | 43,55 | 42,95 | 41,93 | 41,64 | −0,30 | 44,11 | 56,23 | 39,36 |
| `fence` | 51,47 | 51,55 | 49,54 | 48,97 | −0,58 | 46,58 | 59,18 | 38,13 |
| `pole` | 41,74 | 42,13 | 53,04 | 53,22 | +0,18 | 56,94 | 55,54 | 39,41 |
| `traffic light` | 34,06 | 34,07 | 60,73 | 61,98 | +1,26 | 71,16 | 68,90 | 45,56 |
| `traffic sign` | 44,68 | 46,18 | 48,24 | 48,95 | +0,70 | 47,40 | 48,27 | 37,13 |
| `vegetation` | 81,64 | 81,54 | 86,26 | 86,19 | −0,07 | 88,18 | 91,36 | 70,44 |
| `terrain` | 44,35 | 44,25 | 52,69 | 52,31 | −0,38 | 56,77 | 61,55 | 34,78 |
| `sky` | 93,54 | 93,53 | 94,42 | 94,39 | −0,03 | 96,69 | 95,39 | 85,35 |
| `person` | 61,02 | 61,20 | 61,60 | 62,02 | +0,42 | 53,06 | 66,00 | 46,49 |
| `rider` | 56,35 | 56,11 | 63,58 | 63,93 | +0,35 | 62,95 | 75,04 | 52,19 |
| `car` | 85,32 | 85,79 | 90,09 | 90,02 | −0,06 | 91,79 | 86,97 | 81,33 |
| `truck` | 61,77 | 62,57 | 62,83 | 62,52 | −0,31 | 65,85 | 59,37 | 50,77 |
| `bus` | 62,63 | 63,81 | 81,26 | 81,75 | +0,48 | 87,55 | 76,27 | 67,00 |
| `train` | 81,21 | 79,50 | 76,81 | 77,22 | +0,41 | 71,35 | 80,65 | 79,26 |
| `motorcycle` | 68,99 | 67,78 | 59,95 | 59,22 | −0,73 | 59,57 | 68,14 | 51,64 |
| `bicycle` | 51,39 | 51,03 | 58,50 | 58,14 | −0,37 | 60,51 | 75,43 | 42,89 |
| **mIoU (%)** | 63,00 | 63,04 | 67,84 | 67,92 | +0,08 | 68,90 | 72,21 | 57,73 |

### Điều rút ra từ kết quả

- **9/19 lớp tăng IoU trên test.** Mức tăng lớn nhất ở đèn giao thông (+1,26 điểm), biển báo (+0,70) và xe buýt (+0,48). Trong năm lớp mục tiêu, đèn giao thông, tàu hỏa và người đi xe tăng.
- **10/19 lớp giảm.** Xe máy giảm 0,73 điểm, hàng rào giảm 0,58 điểm và địa hình giảm 0,38 điểm. Xe đạp cũng giảm 0,37 điểm. Do đó, mức tăng mIoU chung chưa phản ánh đầy đủ chất lượng ở từng lớp.
- **Lớp còn khó.** Tường có IoU chung thấp nhất (41,64%). Riêng buổi tối, địa hình chỉ đạt 34,78% và biển báo đạt 37,13%. Đây là những nhóm cần kiểm tra khi xem lại dự đoán.

## 8. Chi phí tính toán và giới hạn

Tôi đo độ trễ trên Tesla T4 với FP16, batch 1, ảnh đầu vào 512 × 910 và 100 lượt đo. Ở chế độ một ảnh, SegMAN-S v1 đạt 83,68 ms/ảnh, bản CE trước QC đạt 87,91 ms/ảnh và Run 1 đạt 84,96 ms/ảnh. Trong phép đo riêng trên Run 1, thời gian tăng từ 75,60 lên 822,30 ms/ảnh khi chạy `multi + detail`. Chưa có phép đo tương ứng cho Run 5 nên chưa thể kết luận về tốc độ của cấu hình được chọn.

Tôi thay đổi đồng thời cách crop, hàm loss và gamma giữa Run 4 và Run 5. Hai cấu hình cuối còn khác nhau ở bước hiệu chỉnh theo lớp. Kết quả này chỉ so sánh hai quy trình đầy đủ. Chưa có thử nghiệm tách từng yếu tố hoặc lặp lại với nhiều seed để kết luận soft Dice hay gamma tạo ra mức tăng 0,0819 điểm.

Phần test có 996 ảnh bổ sung, trong đó có ảnh tạo hoặc biến đổi bằng AI. Điểm 67,9214% áp dụng cho **test QC1211 gộp**. Chưa có số đo Run 5 tách riêng trên 1.000 ảnh BDD100K để so với v1.

## 9. Tệp kết quả và cách kiểm tra

**Run 5 đã hoàn thành và lưu trên Google Drive.** [Notebook Run5.ipynb](https://colab.research.google.com/drive/1_0QASb-caZGLhUseGkzZToolwgi_mc66#scrollTo=run5-8) hiển thị `Run 5 DONE`. Tên lượt là `segman_s__colab_t4__NAM__qc1211_run5`.

| Tệp hoặc thư mục | Nội dung đối chiếu |
| :--- | :--- |
| `MyDrive/M33/checkpoints/segman_s__colab_t4__NAM__qc1211_run5/` | `best.pt` và `last.pt` |
| `MyDrive/M33/nam/results/segman_s__colab_t4__NAM__qc1211_run5/` | Thư mục chứa các tệp đánh giá dưới đây |
| `training_complete.json` và `minival_step_11520.json` | Hoàn tất 11.520 bước, có đánh giá epoch 10 |
| `minival_step_10368.json` và `inference.json` | Chọn checkpoint Run 5 tại bước 10.368, `multi + plain`, FP16 |
| `selected_minival_by_time.csv` | Kết quả mini-val của cấu hình đã chọn |
| `metrics_test.json`, `test_by_time.csv` và `test_complete.json` | Chỉ số test chung, IoU từng lớp, ba buổi và trạng thái hoàn thành |

SHA-256 của checkpoint được ghi trong `inference.json` là `b602f01e4ae11354200c098c2a2939fc554a268519260e78fc8d66fb3dbdbe13`.

Tôi đối chiếu các lượt trước bằng [báo cáo SegMAN-S đến Run 4](archive/model_report_run4.html), [báo cáo v1](runs/segman_s__colab_t4__NAM.md) và [thống kê dữ liệu QC1211](data_report.html). Với Run 5, tính lại trung bình 19 IoU từ bảng xuất trên Colab cho kết quả khớp mIoU chung và cả ba buổi ở bốn chữ số thập phân.
