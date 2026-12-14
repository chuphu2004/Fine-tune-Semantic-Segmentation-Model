# Dữ liệu bổ sung cho huấn luyện và Active Learning

## 1. Đưa vào huấn luyện (chỉ sau khi Hương **Release**, README §0.6)

```bash
python progress/thu/domain_adaptation/scripts/export_for_training.py --batches B02 B03 B04 --base-split splits/train.txt --out splits/train_data_v1.txt
```

- Script hard-link ảnh và mask vào `bdd100k_seg/bdd100k/seg/{images,labels}/train/` (tên có tiền tố `add_`, nên không trùng tên BDD). Sau đó nó ghi split mới = `splits/train.txt` + id ảnh thêm. Không cần sửa `src/` hay `splits/`: chỉ cần trỏ config tới split mới, và ghi `data_v1` vào log train.
- Không đưa ảnh thêm vào `minival` hoặc `test`. Hai tập này giữ nguyên BDD để số đo so sánh được với baseline và `data_v0`.
- Đề xuất thứ tự thí nghiệm cho người fine-tune (mỗi bước một run, so per-class IoU với `data_v0`):
  1. `data_v0 + B02 + B04` (ảnh dashcam đêm, gần miền BDD nhất);
  2. thêm `B03` (COCO): có nhiều pixel rider/motorcycle/bicycle nhưng khác miền. Nếu IoU class lớn (road, car) giảm, cân nhắc lấy mẫu B03 với trọng số thấp hơn (ví dụ 0.5) hoặc chỉ giữ ảnh B03 có `timeofday=night`.

## 2. Bảng đặc trưng cho Active Learning — `al_features.csv`

Mỗi dòng là một ảnh thêm: `image_id, batch_id, source_dataset, timeofday, mean_luminance, sharpness, ignore_frac, n_target_classes, target_classes, label_origin, can_review` và `frac_<class>` (tỉ lệ pixel của 19 class).

## 3. Chọn ảnh cho vòng sau — `scripts/al_select.py`

Hàm thu nhận (acquisition) theo class, đúng vòng lặp README §0.1 bước 4 ("class nào còn IoU thấp thì Thư ưu tiên ở lô sau"):

`value(img) = Σ_c (1 − IoU_c) · 1[frac_c(img) ≥ 2e-4] · w_night`, với `w_night = 1.5` cho ảnh đêm. Nếu có file độ bất định theo ảnh của model hiện tại (ví dụ entropy softmax trung bình), cộng thêm `λ · uncertainty` đã chuẩn hóa.

```bash
python progress/thu/domain_adaptation/scripts/al_select.py --per-class results/<run>/per_class_minival.csv --k 150
# tùy chọn: --uncertainty unc.csv --lam 1.0   (unc.csv: image_id,uncertainty)
```

Đầu ra: `al/al_ranked.csv` và `al/next_150.txt`. Dùng IoU của **minival**, không dùng test, để không chọn dữ liệu theo tập đánh giá (pipeline.md §12, quy tắc 2).

## 4. Nguồn ứng viên cho các vòng sau (chưa đưa vào lô)

- NightCity còn tối đa 2069 − 260 = 1809 ảnh đạt mọi bộ lọc (chưa trừ frame gần trùng) (`qc_self/B02/candidates_all.csv`). Chạy lại `prepare_nightcity.py` với `--n` lớn hơn để tạo lô mới.
- COCO còn khoảng 5400 ứng viên cảnh đường phố (`qc_self/B03/candidates_all.csv`).
