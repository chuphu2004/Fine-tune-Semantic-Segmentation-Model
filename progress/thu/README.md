# progress/thu: Thêm dữ liệu cho class thiểu số (Thư)

Thư mục này chứa toàn bộ phần việc của Thư trong đề M33, theo vai trò mô tả ở README1 §0.4.

> 📁 **Dữ liệu (ảnh, mask, gói bàn giao) trên Google Drive, thư mục `M33_data_Thu`, ai có link đều xem được:**
> **https://drive.google.com/drive/folders/1OMgEHXbA_UfMY2Vfd4n39ZcRWfNEgde6?usp=sharing**
>
> Ảnh và mask không được commit lên GitHub (README1 §0.2, quy tắc 5). Tải về từ link trên.

**Trạng thái (2026-12-07):** lô **B01** đã xong (500 ảnh copy-paste cho rider, bicycle, motorcycle, person) và đang **chờ Hương QC**. Chưa Release, chưa được dùng để train.

## 1. Đọc theo thứ tự này

| # | File | Đọc để biết |
|---|---|---|
| 1 | `HANDOVER.md` | Tóm tắt 1 trang: đã làm gì, số liệu chính, đã kiểm gì, hạn chế, việc tiếp theo, bản nháp decision log |
| 2 | `batches/B01.md` | Mô tả lô B01: mục tiêu, phương pháp, quy tắc đặt vật, thống kê pixel 19 class, tự kiểm, câu hỏi cho team |
| 3 | `batches/B01/evidence/README.md` | Hồ sơ bổ sung: mapping, `can_review`, bằng chứng lọc rò rỉ, thống kê filtering, 9 giới hạn |
| 4 | `PROGRESS.md` | Nhật ký theo ngày, gồm cả các lần sinh thử đã huỷ và lý do huỷ |

## 2. Cây thư mục

```
progress/thu/
├── README.md                     ← file này
├── HANDOVER.md                   tóm tắt bàn giao
├── PROGRESS.md                   nhật ký làm việc (mục mới nhất ở trên)
├── data_manifest.csv             manifest của mọi ảnh đã thêm (mỗi ảnh 1 dòng; hiện có 500 dòng của B01)
├── near_dup_blocklist.csv        338 frame của train.txt bị cấm dùng (cùng video hoặc gần trùng với minival/test)
├── scripts/
│   ├── near_dup_blocklist.py     tạo near_dup_blocklist.csv
│   ├── copy_paste_batch.py       sinh một lô copy-paste (có --dry-run để thống kê và kiểm tái tạo)
│   ├── check_batch.py            tự kiểm lô theo bước 1 QC + thống kê + preview
│   └── batch_evidence.py         tạo hồ sơ bổ sung: mapping, can_review, leakage
└── batches/
    ├── B01.md                    mô tả lô B01
    ├── near_dup_calibration.jpg  ảnh dùng để chọn ngưỡng dHash bằng mắt
    ├── train_vs_eval_dhash_all.csv  dHash của cả 6500 frame train so với ảnh đánh giá gần nhất
    └── B01/
        ├── self_check.json         kết quả tự kiểm: OK
        ├── class_stats.csv         thống kê pixel/ảnh của 19 class; data_v0 → data_v0 + B01
        ├── filtering_stats.json    số lượng bị loại ở từng bước lọc
        ├── reproducibility_check.json  chạy lại với seed 2026 khớp 500/500 ảnh
        ├── instance_pool.json      số vật dùng được theo class
        ├── gen_config.json         tham số đã dùng khi sinh lô
        ├── preview.jpg             12 ảnh mẫu (khung vàng là vật dán)
        └── evidence/
            ├── README.md           hướng dẫn hồ sơ bổ sung
            ├── mapping.csv         622 dòng: ảnh B01 ← ảnh nguồn vật + ảnh nền
            ├── can_review.csv      242 ảnh cần duyệt kỹ, kèm lý do
            └── leakage/
                ├── near_dup_blocklist_338.csv   bản sao danh sách 338 frame bị loại
                ├── used_frames.csv              790 frame đã dùng, kèm các cờ kiểm tra
                ├── aug_vs_eval_dhash.csv        500 ảnh B01 so với ảnh minival/test gần nhất
                ├── leakage_verification.json    tổng hợp kiểm rò rỉ: PASS
                ├── blocked_examples.jpg         ví dụ frame bị chặn và ảnh đánh giá tương ứng
                └── dhash_calibration.jpg        bản sao ảnh hiệu chỉnh ngưỡng
```

**Nằm ngoài thư mục này:**

| Đường dẫn | Nội dung |
|---|---|
| `added_data/B01/` | 500 ảnh `add_B01_nnnn.jpg` + 500 mask `add_B01_nnnn_train_id.png` (107 MB). **Không commit**. Lấy từ [Drive M33_data_Thu](https://drive.google.com/drive/folders/1OMgEHXbA_UfMY2Vfd4n39ZcRWfNEgde6?usp=sharing) |
| `handover/M33_Thu_B01_handover.zip` | **Gói bàn giao duy nhất**: dữ liệu, manifest, tài liệu, hồ sơ, script (104.5 MB). Có trên [Drive M33_data_Thu](https://drive.google.com/drive/folders/1OMgEHXbA_UfMY2Vfd4n39ZcRWfNEgde6?usp=sharing). Kiểm tra file tải về bằng sha256 `4ceff8e8e1bb006a4a309d380c9d2d53cccc46e2dbbff54ac4829f5aa61dc9f0` |
| `handover/M33_B01_for_QC.zip`, `handover/M33_B01_supplement.zip` | Hai gói cũ. Nội dung đã nằm trọn trong gói bàn giao ở trên |

## 3. Tóm tắt nhanh

- **Phương pháp:** Copy-Paste Augmentation, không dùng AI hay model sinh ảnh. Cắt vật cùng mask ground-truth gốc từ một ảnh trong `train.txt`, rồi dán sang ảnh nền khác cũng thuộc `train.txt`. Vật giữ nguyên toạ độ dọc và tỉ lệ, chân vật phải nằm trên mặt đất, độ sáng vùng quanh vật phải khớp.
- **Kết quả** (số ảnh có class trong data_v0 → data_v0 + B01): rider 335 → 545, motorcycle 246 → 418, bicycle 419 → 705, person 2272 → 2518.
- **Đã kiểm:** format OK; rò rỉ PASS (0 frame thuộc minival/test, 0 frame chung video); chạy lại khớp 500/500 ảnh.
- **Chưa làm:** class train (chỉ 11 vật dùng được), traffic light, traffic sign, wall.
- **Lưu ý:** danh sách class chọn theo tỉ lệ pixel, chưa được team AI xác nhận bằng per-class IoU.
- **Phát hiện cần báo team:** `splits/train.txt` có 299 frame cùng video với minival và 36 với test, nên kết quả minival/test có thể bị đẩy cao.

## 4. Chạy lại

**Yêu cầu:**
- Python 3.11 với numpy, pandas, pillow, scipy, matplotlib, pyyaml. Không cần GPU.
- Dùng các file chung ở gốc repo:
  - `configs/data.yaml`;
  - `src/constants.py`, `src/data_io.py`;
  - `splits/{train,minival,test}.txt`;
  - `results/data_stats/per_image_hist_train.npz` (tạo bằng `scripts/class_stats.py`).
- Dữ liệu `archive.zip` đã giải nén vào `data/`. Muốn dùng lại lô B01 mà không sinh lại: tải từ Drive, đặt vào `added_data/B01/`, rồi chạy `check_batch.py` để kiểm sha256 với manifest.

**Lệnh chạy, từ gốc repo:**
```
python progress/thu/scripts/near_dup_blocklist.py                                                   # 1. danh sách frame bị cấm
python progress/thu/scripts/copy_paste_batch.py --batch-id B01 --n-images 500 --seed 2026             # 2. sinh lô (thư mục đích phải trống)
python progress/thu/scripts/check_batch.py --batch-id B01                                           # 3. tự kiểm, phải in SELF-CHECK OK
python progress/thu/scripts/batch_evidence.py --batch-id B01                                        # 4. tạo mapping, can_review, leakage
python progress/thu/scripts/copy_paste_batch.py --batch-id B01 --n-images 500 --seed 2026 --dry-run   # 5. thống kê filtering + kiểm tái tạo
```

**Lô mới:** dùng mã khác (`--batch-id B02`, …). Script từ chối ghi đè lô đã có. Muốn dán thêm class train thì thêm cờ `--with-train` (mặc định tắt).

## 5. Quy ước (theo README1 §0.4)

- Tên file: `add_<batch_id>_<nnnn>.jpg` và `add_<batch_id>_<nnnn>_train_id.png`. Mask là PNG mode L, 1280×720, giá trị 0–18 và 255.
- Mỗi ảnh có 1 dòng trong `data_manifest.csv`. Các lô sau ghi nối tiếp vào cùng file này.
- Chỉ dùng frame của `splits/train.txt` và không nằm trong `near_dup_blocklist.csv`. Không bao giờ dùng minival, test, hay ảnh cùng video với chúng.
- Mỗi lô có một file `batches/<batch_id>.md` và thư mục `batches/<batch_id>/`. Sau mỗi buổi làm việc thì thêm một mục vào `PROGRESS.md`.
