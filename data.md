# M33 — Xử lý dữ liệu BDD100K Semantic Segmentation

> **Dành cho:** agent / thành viên của team M33 (Fine-tune Semantic Segmentation Model).
> **Đọc cùng:** `pipeline.md` (train, đánh giá, ensemble).
> **Nguyên tắc số 1:** mọi thứ trong file này là **hợp đồng chung của 5 người**. Không tự ý đổi split, class, cách resize mask, cách tính metric. Muốn đổi → hỏi team, sửa file này, commit, báo nhóm.

---

## 0. Tóm tắt quyết định

| Hạng mục | Quyết định |
|---|---|
| Nguồn dữ liệu | Mask **có sẵn** của BDD100K semantic segmentation (chưa dùng mask tự gán nhãn) |
| Số class | 19 class (trainId 0–18, chuẩn Cityscapes), `255` = ignore |
| Ảnh gốc | 1280×720 (W×H), JPG |
| Split train | `train` gốc (7000) **trừ** 500 ảnh → **6500 ảnh** (`splits/train.txt`) |
| Split chọn checkpoint | 500 ảnh tách từ `train` gốc, seed 42 → `splits/minival.txt` |
| Split báo cáo cuối | `val` gốc (1000 ảnh) → `splits/test.txt` — **chỉ chạy khi đã chốt model** |
| `test` gốc của BDD (2000) | **Không dùng** (không có nhãn công khai) |
| Độ phân giải đánh giá | **Native 720×1280**, luôn luôn |
| Nội suy mask | **Nearest** (không bao giờ bilinear) |

Lý do tách minival: nếu chọn checkpoint / tune ensemble trên chính tập báo cáo thì mIoU báo cáo bị "lạc quan" giả. `test.txt` chỉ được chạm vào ở bước đánh giá cuối.

---

## 1. Tải dữ liệu (làm **một lần** cho cả team)

BDD100K cần đăng ký tài khoản ở trang chính thức (https://bdd-data.berkeley.edu/). Agent **không tự tải được** — một người trong team (vai trò **Data owner**, xem mục 8) tải 2 gói:

1. **10K Images** — `bdd100k_images_10k.zip` (ảnh train/val/test của bộ 10k)
2. **Segmentation labels** — `bdd100k_sem_seg_labels_trainval.zip`

Data owner upload **nguyên 2 file zip** lên thư mục Google Drive chung: `MyDrive/M33/data_raw/`, rồi share thư mục cho cả team (người nhận bấm "Add shortcut to Drive" để thấy trong `MyDrive`).

> Nếu ai dùng một bản mirror khác (Kaggle, v.v.) thì **bắt buộc** chạy `scripts/check_data.py` (mục 4) và so số lượng file với bảng ở mục 2. Không khớp → không dùng.

### Lấy dữ liệu về máy train

- **Colab (free/Pro):** KHÔNG đọc ảnh trực tiếp từ Drive khi train (rất chậm). Mỗi session copy zip về ổ local rồi giải nén:
  ```bash
  mkdir -p /content/data && cd /content/data
  cp /content/drive/MyDrive/M33/data_raw/*.zip .
  unzip -q bdd100k_images_10k.zip
  unzip -q bdd100k_sem_seg_labels_trainval.zip
  ```
  Script tương ứng: `scripts/prepare_data.sh <đường_dẫn_thư_mục_zip> <đích>`.
- **GPU riêng:** tải zip một lần về ổ SSD, giải nén, sửa `data_root` trong `configs/data.yaml`.

---

## 2. Cấu trúc thư mục kỳ vọng sau khi giải nén

```
<data_root>/bdd100k/
├── images/10k/
│   ├── train/   # 7000 .jpg
│   ├── val/     # 1000 .jpg
│   └── test/    # 2000 .jpg  (không dùng)
└── labels/sem_seg/
    ├── masks/
    │   ├── train/   # 7000 .png  ← dùng cái này
    │   └── val/     # 1000 .png
    ├── colormaps/   # ảnh màu để xem — KHÔNG dùng để train
    ├── polygons/    # không dùng
    └── rles/        # không dùng
```

- Ảnh và mask ghép với nhau theo **tên file không đuôi** (`abc123.jpg` ↔ `abc123.png`).
- Mask trong `masks/` là ảnh 1 kênh, giá trị pixel = trainId (0–18) hoặc 255.
- Nếu cấu trúc thực tế lệch với sơ đồ trên (tên thư mục khác do phiên bản release), **chỉ sửa đường dẫn trong `configs/data.yaml`**, không sửa code, và ghi chú lại ở mục 9.

`configs/data.yaml`:
```yaml
data_root: /content/data            # đổi theo máy
img_dir:   bdd100k/images/10k
mask_dir:  bdd100k/labels/sem_seg/masks
splits_dir: splits                  # nằm trong repo
num_classes: 19
ignore_index: 255
orig_size: [720, 1280]              # H, W
mean: [0.485, 0.456, 0.406]         # mặc định ImageNet; model HF có thể override (xem pipeline.md)
std:  [0.229, 0.224, 0.225]
```

---

## 3. Danh sách class & bảng màu (dùng chung cho visualization)

Thứ tự này **trùng** với Cityscapes trainId → các checkpoint pretrained trên Cityscapes dùng được ngay mà không cần đổi nhãn.

| trainId | Tên | RGB |
|---:|---|---|
| 0 | road | (128, 64, 128) |
| 1 | sidewalk | (244, 35, 232) |
| 2 | building | (70, 70, 70) |
| 3 | wall | (102, 102, 156) |
| 4 | fence | (190, 153, 153) |
| 5 | pole | (153, 153, 153) |
| 6 | traffic light | (250, 170, 30) |
| 7 | traffic sign | (220, 220, 0) |
| 8 | vegetation | (107, 142, 35) |
| 9 | terrain | (152, 251, 152) |
| 10 | sky | (70, 130, 180) |
| 11 | person | (220, 20, 60) |
| 12 | rider | (255, 0, 0) |
| 13 | car | (0, 0, 142) |
| 14 | truck | (0, 0, 70) |
| 15 | bus | (0, 60, 100) |
| 16 | train | (0, 80, 100) |
| 17 | motorcycle | (0, 0, 230) |
| 18 | bicycle | (119, 11, 32) |
| 255 | ignore | (0, 0, 0) |

Đặt bảng này **một chỗ duy nhất** trong code: `src/constants.py` (`CLASS_NAMES`, `PALETTE`). Mọi script import từ đó.

---

## 4. Kiểm tra dữ liệu — `scripts/check_data.py`

Chạy sau khi giải nén, **trước khi train lần đầu** trên mỗi máy. Script phải:

1. Đếm số ảnh/mask mỗi split; báo lỗi nếu ≠ 7000 / 1000.
2. Kiểm tra mỗi ảnh có đúng 1 mask cùng tên và ngược lại.
3. Với **toàn bộ** mask (hoặc ít nhất 500 mask ngẫu nhiên trên Colab free):
   - đọc bằng `PIL.Image.open(p)` rồi `np.array(...)` — **không** `.convert("RGB")`;
   - shape phải là `(720, 1280)` (2 chiều);
   - `np.unique` ⊂ `{0..18, 255}`.
4. Với 20 ảnh ngẫu nhiên: kiểm tra ảnh RGB có shape `(720, 1280, 3)`.
5. In kết quả dạng `OK` / `FAIL: <lý do>` và exit code ≠ 0 nếu có FAIL.

Lỗi hay gặp mà script phải bắt được:
- Đọc nhầm thư mục `colormaps/` (mask 3 kênh RGB) thay vì `masks/`.
- Mask mode `"P"` bị convert sang RGB → giá trị sai.
- Ảnh bị resize trước (bản mirror) → shape khác 720×1280.

---

## 5. Tạo split — `scripts/make_splits.py` (Data owner chạy **một lần**)

```text
python scripts/make_splits.py --data-root <data_root> --seed 42 --minival-size 500
```

Logic:
1. Lấy danh sách tên (stem) trong `images/10k/train`, **sort** theo tên (để kết quả không phụ thuộc thứ tự hệ điều hành).
2. `random.Random(42).shuffle(...)`; 500 tên đầu → `minival.txt`, còn lại → `train.txt`.
3. `val` gốc (sort) → `test.txt`.
4. Từ `test.txt` chọn **24 ảnh** (`Random(7)`) → `vis_ids.txt` (ảnh cố định để mọi model visualize trên cùng ảnh).
5. Mỗi dòng trong file `.txt` là **stem** (không đuôi, không đường dẫn).
6. Kiểm tra: 3 file không giao nhau; tổng train+minival = 7000; test = 1000.
7. Kiểm tra minival có đủ 19 class (dựa trên mục 6). Nếu class nào có < 3 ảnh trong minival → in cảnh báo (không đổi seed, chỉ ghi chú ở mục 9).

**Commit `splits/*.txt` vào repo.** Từ đó trở đi, không ai chạy lại script này. Agent các thành viên khác: **chỉ đọc** `splits/`, không tự tạo split.

---

## 6. Thống kê dữ liệu (EDA) — `scripts/class_stats.py`

Data owner chạy trên `train.txt`, lưu `results/data_stats/`:

- `pixel_freq.csv`: số pixel và % pixel của mỗi class (bỏ 255).
- `image_freq.csv`: số ảnh có chứa mỗi class.
- `class_freq.png`: bar chart log-scale % pixel theo class.
- `samples.png`: lưới 8 ảnh train (ảnh | mask tô màu overlay).
- `ignore_ratio`: % pixel = 255 trên toàn tập.

Dùng để:
- Viết phần "Dataset" trong báo cáo.
- Giải thích per-class IoU thấp ở các class hiếm (thường là `train`, `motorcycle`, `rider`, `bicycle`, `wall`).
- Tính **class weights** nếu ai chọn loss có trọng số: `w_c = 1 / log(1.02 + p_c)` (p_c = tỉ lệ pixel), chuẩn hoá về trung bình 1. Lưu ở `results/data_stats/class_weights.json` để mọi người dùng cùng một bộ.

---

## 7. Tiền xử lý & augmentation (dùng chung — cài trong `src/transforms.py`)

Dùng thư viện `albumentations` (hoặc tự viết bằng torchvision v2), nhưng **cả team dùng cùng một file**. Tham số kích thước lấy từ hardware profile (`pipeline.md` §3), không hard-code.

### Train
Theo đúng thứ tự:
1. **Resize** ảnh và mask sao cho cạnh ngắn = `base_short` (profile: 512 với Colab free, 720 với Pro / GPU lớn). Ảnh: bilinear. Mask: **nearest**.
2. **Random scale** hệ số ∈ [0.5, 2.0] (ảnh bilinear, mask nearest).
3. **Random crop** `crop_size` (profile: 512×512 hoặc 512×1024 / 720×720). Nếu ảnh nhỏ hơn crop → **pad**: ảnh pad 0, mask pad **255**. Ưu tiên crop "cat_max_ratio = 0.75" (thử lại tối đa 10 lần nếu 1 class chiếm > 75% crop) — tuỳ chọn, mặc định bật.
4. **Horizontal flip** p=0.5.
5. **Color jitter** (photometric) p=0.5: brightness/contrast 0.2, saturation 0.2, hue 0.05.
6. **Normalize** bằng mean/std của model (xem `pipeline.md` §4 — SegFormer/Mask2Former HF dùng mean/std ImageNet, trùng mặc định).
7. ToTensor; mask → `torch.long`.

**Không** dùng: xoay, vertical flip, elastic, cutout trên mask — không hợp với ảnh lái xe.

### Val / test (minival, test)
1. Ảnh: resize cạnh ngắn = `eval_short` (mặc định = `base_short`), normalize.
2. **Mask giữ nguyên 720×1280.** Logits của model được upsample (bilinear) về **720×1280** trước khi argmax / tính metric.
   → Mọi model, mọi máy đều được chấm ở cùng độ phân giải, so sánh được.

### DataLoader
- `num_workers`: Colab = 2, GPU riêng = 4–8.
- `pin_memory=True`, `persistent_workers=True` khi `num_workers>0`.
- `drop_last=True` cho train.

---

## 8. Phân vai liên quan tới data

| Vai trò | Việc | Ai (điền tên) |
|---|---|---|
| **Data owner** | Tải BDD100K, upload Drive, chạy `make_splits.py`, `class_stats.py`, commit `splits/` + `results/data_stats/` | ____ |
| Mọi thành viên | Chạy `check_data.py` trên máy mình trước khi train; không sửa `splits/` | cả team |

Data owner xong việc → nhắn nhóm commit hash chứa `splits/`. Các thành viên khác pull về rồi mới train.

---

## 9. Mở rộng sau: mask tự gán nhãn (chưa làm — chỉ chừa chỗ)

Đề M33 có câu "Train model segmentation từ mask học viên tạo". Hiện team **dùng mask có sẵn**. Nếu sau này thêm mask tự tạo:

- Mask tự tạo phải cùng định dạng: PNG 1 kênh, 720×1280, giá trị trainId 0–18 / 255, tên trùng stem ảnh BDD.
- Đặt ở `<data_root>/custom_masks/` và tạo split mới `splits/custom_train.txt`.
- Dataset class đã hỗ trợ đổi `mask_dir` + file split qua config → **không cần sửa pipeline**.
- Tập `test.txt` giữ nguyên để so sánh với kết quả hiện tại.

### Nhật ký sai lệch dữ liệu
(Ghi lại mọi điểm thực tế khác với file này: đường dẫn, số lượng, cảnh báo class hiếm trong minival…)

- **2026-12-03 — máy local (RTX 3060) dùng bản Kaggle `solesensei_bdd100k`, không phải zip chính thức.** Cấu trúc: `bdd100k_seg/bdd100k/seg/{images,labels}/{train,val}/`, mask tên `<stem>_train_id.png` (không phải `<stem>.png`). Chỉ sửa đường dẫn là không đủ → thêm khóa `mask_suffix` vào `configs/data.yaml` (mặc định `.png` cho zip chính thức). `check_data.py`: ALL OK (7000/1000, ghép 1-1, toàn bộ 8000 mask 2-D 720×1280, giá trị 0–18/255).
- **2026-12-03 — `splits/` được tạo từ bản Kaggle** (seed 42, minival 500, vis 24). README §2.1 ghi 10 ảnh lệch tên giữa các bản Kaggle → nếu Data owner tạo split từ zip chính thức, so sánh stem hai bản trước khi commit; cả team chỉ dùng **một** bản `splits/`.
- **2026-12-03 — minival: class `train` chỉ có trong 2 ảnh** (< 3, xem §5 bước 7). Không đổi seed. IoU `train` trên minival không đáng tin; đọc IoU `train` trên test.
- **2026-12-03 — `class_stats.py` trên `train.txt` (6500 ảnh):** ignore (255) = 18.649% pixel. Class weights ở `results/data_stats/class_weights.json`.
