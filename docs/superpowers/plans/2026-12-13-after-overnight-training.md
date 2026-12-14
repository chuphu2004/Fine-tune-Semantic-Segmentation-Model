# Kế hoạch sáng 2026-12-13: sau khi train qua đêm xong

Mục tiêu: có số liệu cuối cho buổi trình bày trước 12:00. Không chạy eval nào trên GPU khi training đang chạy. Lần chạy chung trước đó (12-12, 22:43–23:07) làm training chậm gấp đôi.

## 1. Đang chạy qua đêm (tự động)

Hàng đợi `configs/queue/bonus_20261212.yaml` chạy bằng Task Scheduler (task `M33_run_queue`). Log ở `checkpoints/run_queue.log`.

| Run | Khác `PHUBNREAL` ở điểm | Xong dự kiến |
|---|---|---|
| `segformer_b2__gpu_12g__PHUBNREALS2` | seed 2 | ~01:50 |
| `segformer_b2__gpu_12g__PHUBNREALNOSYN` | bỏ 1046 ảnh tổng hợp (phu_dark, phu_night, m33) khỏi bonus train (`splits/extra/bonus_train_no_synth.txt`) | ~06:20 |
| `segformer_b2__gpu_12g__PHUBNREALS3` | seed 3 | ~10:50 |

## 2. Tự động sau khi hàng đợi xong: `_reports/after_queue.sh`

Script này đang chờ ở chế độ nền trong phiên Claude. Nó làm lần lượt:

1. Chấm theo từng ảnh (`_reports/groups/per_image.py`) cho 3 run mới. 7 run B2 cũ đã có file `.npz` nên được bỏ qua.
2. Ensemble 3 seed của REAL: `python -m src.ensemble --runs <REAL> <S2> <S3> --report-on test bonus_test --name b2_real_seeds`.
3. Tạo lại `_reports/model_report.html`.
4. Chấm theo từng ảnh cho 5 run B1 và 2 zero-shot, rồi tạo lại HTML lần nữa.

Dự kiến xong khoảng 11:30.

Nếu phiên Claude đã đóng, chạy tay từ thư mục repo:

```
bash _reports/after_queue.sh
```

Script tự bỏ qua các model đã có file `.npz`.

## 3. Việc làm tay, khoảng 11:30–12:00

1. Kiểm tra `checkpoints/run_queue.log` không có dòng `FAILED` hay `gave up`.
2. Mở `_reports/model_report.html` và đọc ba điểm sau:
   - **REAL qua 3 seed**: tính trung bình ± độ lệch trên BDD test, bonus_test, gộp test và từng ca. Đây là mức nhiễu thật. Chênh lệch nhỏ hơn khoảng 2 lần độ lệch thì chưa kết luận được.
   - **NOSYN so với REAL**:
     - Nếu chênh lệch nằm trong nhiễu: ảnh tổng hợp không còn giúp khi đã có ảnh đêm thật, và team không cần sinh thêm.
     - Xem thêm phần "Theo ca và nguồn ảnh", ca tối: so riêng ảnh AI với ảnh thật (ACDC, NightCity).
   - **Ensemble 3 seed so với REAL đơn**: mức tăng có đáng với thời gian suy luận gấp 3 không.
3. Chốt model cho buổi trình bày:
   - Công thức là REAL.
   - Checkpoint dùng là seed có điểm chọn = (minival + bonus_val) / 2 cao nhất. Không chọn trên test.
   - Báo kèm trung bình ± độ lệch của 3 seed.
4. Làm slide từ HTML. Báo cả ba con số: BDD test, bonus_test và gộp.
5. **Hỏi Phu trước khi commit và push** các thay đổi sau:
   - kết quả của MSI, S2, NOSYN, S3 và `ensemble__b2_real_seeds`;
   - `scripts/run_queue.py` (sửa `python_procs`);
   - `scripts/extra_splits.py` và `splits/extra/bonus_train_no_synth.txt`;
   - file queue yaml.

   Không push `_reports/`.
6. Sau khi hàng đợi đã dừng, sửa `scripts/run_queue.cmd`: bỏ lệnh `pause` ở cuối. Lệnh này giữ task ở trạng thái Running, nên lần `Start-ScheduledTask` sau bị bỏ qua. Không sửa file `.cmd` trong lúc nó đang chạy.

## 4. Sau buổi trình bày (team quyết định)

- Đưa ảnh đêm thật vào bonus_val. Dùng thêm 818 ảnh đêm thật đang bị loại, nhưng phải chia lại split theo nhóm recording và thành phố.
- Bỏ khỏi bonus_test (hoặc chuyển sang train) 108 ảnh phu_dark/phu_night. Các ảnh này được vẽ lại từ ảnh BDD train, bằng chứng nằm trong `synth_night/*/provenance.jsonl`.
- Thống nhất quy ước nhãn `traffic sign` giữa Mapillary và BDD cho cả train lẫn test.
- Dừng các hướng sau: trọng số lớp, đổi loss, train dài hơn. Bỏ B3.
