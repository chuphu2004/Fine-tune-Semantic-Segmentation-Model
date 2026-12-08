# Phương án mở rộng dữ liệu (data_v1 → data_v2) · Nhánh `vanh`

## 1. Bối cảnh và mục tiêu

Từ thống kê `data_v0` (6.500 ảnh train, 500 minival, 1.000 test) và chẩn đoán checkpoint CE 8.000 bước trên nhánh `vanh`:

- **Các lớp cực hiếm**: `train` chỉ có 54 ảnh trên toàn bộ 8.000 ảnh có mask (chỉ 3 ảnh tối/đêm), `motorcycle` (28 ảnh tối/đêm), `bicycle` (43), `rider` (38), `bus` (63), `wall` (89).
- **Các lớp vật thể nhỏ**: `traffic light`, `pole`, `traffic sign` xuất hiện ở nhiều ảnh nhưng tỉ lệ pixel rất nhỏ và suy giảm mạnh vào khung giờ chiều–tối/đêm.
- **Lộ trình 2 pha**:
  1. **`data_v1` (Dữ liệu ngoài có sẵn nhãn + Domain Adaptation)**: Bổ sung nhanh dữ liệu có GT chuẩn từ các bộ lái xe tương thích 19 lớp Cityscapes để kéo các lớp hiếm và ảnh ban đêm mà không tốn công gán nhãn tay.
  2. **`data_v2` (Active Learning có người review trên `BDD100K 100K`)**: Dùng model đã cải thiện từ `data_v1` để lọc ảnh khó đúng domain BDD100K, pre-label và review sửa tay.

Mọi thử nghiệm đều giữ cố định `splits/minival.txt` (500 ảnh), `splits/test.txt` (1.000 ảnh) và `splits/vis_ids.txt` (24 ảnh) để so sánh công bằng `data_v0 → data_v1 → data_v2`.

---

## 2. Tổ chức và nơi lưu trữ dữ liệu tổng hợp

### Nguyên tắc lưu trữ
- **Không commit ảnh/mask lên Git** (giới hạn dung lượng GitHub và điều khoản dataset; `.gitignore` đã chặn `*.zip`, `bdd100k*`, `external_data/`).
- **Chỉ commit lên Git**: tài liệu phương án, script lọc/chuẩn hóa, file cấu hình YAML, và danh sách ID split (`splits/train_v1.txt`, `splits/train_v2.txt` — chỉ nặng vài chục KB).
- **Không nhân bản 6.500 ảnh BDD100K gốc**: Giữ nguyên bộ BDD100K gốc (`data_v0`), chỉ đóng gói riêng **phần ảnh/mask bổ sung** đã chuẩn hóa thành một file ZIP gọn nhẹ.

### Đóng gói và nơi để file dữ liệu
Sau khi chạy script lọc và chuẩn hóa **1 lần duy nhất**, đóng gói phần bổ sung thành:
- `m33_external_v1.zip` (ước tính ~400–800 MB) cho Pha 1, cấu trúc:
  ```text
  external_v1/
  ├── images/train/<source>_<stem>.jpg
  ├── labels/train/<source>_<stem>_train_id.png
  └── manifest_v1.csv          # nguồn, tên gốc, các lớp hiếm có mặt, độ sáng
  ```
- `m33_al_v2.zip` cho Pha 2 (cùng cấu trúc `images/train/` và `labels/train/`).

Nơi lưu trữ phù hợp với quy trình hiện tại của nhóm:
1. **Google Drive (dùng cho Colab)**: Lưu tại `MyDrive/M33/data_v1/m33_external_v1.zip` (cùng thư mục gốc `DRIVE_FOLDER = "/content/drive/MyDrive/M33"` trong `notebooks/colab_train.ipynb`). Khi mở phiên Colab, giải nén vào ổ cục bộ `/content/data/` chung với BDD100K.
2. **Kaggle Private Dataset (khuyên dùng để chia sẻ giữa Phú, Nam và Việt Anh)**: Upload `m33_external_v1.zip` làm một Private Dataset (ví dụ `m33-data-v1-external`), gắn qua *Add Input* cùng `solesensei_bdd100k` để cả nhóm đọc chung không tốn băng thông Drive.
3. **Máy cá nhân (local)**: Chỉ giải nén tạm vào `external_data/` (đã nằm trong `.gitignore`) khi cần chạy script kiểm tra hoặc lọc dữ liệu.

---

## 3. Pha 1 (`data_v1`): Dữ liệu ngoài có sẵn nhãn & Domain Adaptation

### 3.1. Nguyên tắc lọc: chỉ tập trung vào các lớp yếu

Mọi nguồn ảnh bổ sung (cả `data_v1` lẫn `data_v2`) **không lấy tràn lan**, mà **chỉ tuyển chọn các ảnh có chứa lớp yếu mục tiêu** (đặc biệt trong bối cảnh chiều tối, ban đêm, đêm mưa):

- **Nhóm lớp yếu ưu tiên cao nhất (Tier 1 — cực hiếm hoặc recall rất thấp)**: `train` (16), `traffic light` (6), `rider` (12), `motorcycle` (17), `bicycle` (18), `pole` (5).
- **Nhóm lớp yếu ưu tiên thứ 2 (Tier 2 — IoU thấp, hay nhầm nền)**: `wall` (3), `bus` (15), `traffic sign` (7), `fence` (4), `terrain` (9).
- **Điều kiện nhận ảnh**: Ảnh phải chứa ít nhất 1 lớp Tier 1 (hoặc ≥ 2 lớp Tier 2 ở bối cảnh đêm/đêm mưa) vượt ngưỡng pixel tối thiểu sau chuẩn hóa `1280×720` (ví dụ `≥ 100 px` với `traffic light`/`pole`/`traffic sign`, `≥ 300 px` với `train`/`rider`/`motorcycle`/`bicycle`/`bus`/`wall`) để tránh lấy ảnh chỉ có vài pixel nhiễu. Loại bỏ các ảnh chỉ chứa lớp mạnh (`road`, `sky`, `car`, `building`, `vegetation`, `sidewalk`, `person`, `truck`).
- **Xếp hạng lấy mẫu**: Ưu tiên tuyệt đối `train` → `motorcycle`/`bicycle`/`rider` → `traffic light`/`pole`/`bus`/`wall` (đặc biệt ảnh tối/đêm mưa) cho đến khi đủ hạn mức từng nguồn.
- **Lưu ý về mask**: Chỉ *lọc ảnh* theo lớp yếu, nhưng **vẫn giữ đủ nhãn 19 lớp trên toàn bộ mask của ảnh được chọn** (không đổi các lớp mạnh thành `255`) để model học đúng ranh giới giữa lớp yếu và nền, tránh dự đoán tràn (false positive).

### 3.2. Chốt danh sách nguồn dữ liệu

| Ưu tiên | Bộ dữ liệu | Mục tiêu bù (chỉ lọc ảnh có lớp yếu) | Chuẩn nhãn & tỉ lệ khung hình | Quy mô dự kiến |
|---|---|---|---|---|
| 1 | **ACDC (`night` + `rain`)** | Lớp yếu trong ảnh **ban đêm** và **mưa/đường ướt** đúng góc dashcam | Khớp 100% 19 `trainId` (0 cần map). Ảnh `1920×1080` đúng `16:9` → resize thẳng `1280×720` | Lọc từ `night` + `rain` các ảnh chứa lớp yếu (~300–600 ảnh) |
| 2 | **NightCity / NightCity+** | Lớp yếu (`traffic light`, `pole`, `bus`, `rider`, `bicycle`, `motorcycle`, `wall`, `train`) trong ảnh **tối & đêm / đêm đường ướt** | Khớp 100% 19 `trainId` (0 cần map). Ảnh `1024×512` (`2:1`) → crop nhẹ 2 bên về `16:9` rồi resize `1280×720` | ~600–1.000 ảnh (chỉ lấy ảnh chứa lớp yếu đạt ngưỡng pixel) |
| 3 | **Mapillary Vistas** | Gom mạnh lớp cực hiếm: `train`, `rider`, `motorcycle`, `bicycle`, `wall`, `bus` (ưu tiên ảnh tối/mưa) | Map 65/124 lớp → 19 `trainId` (lớp dư → `255`). Chỉ lấy ảnh ngang (`1.5 ≤ W/H ≤ 2.0`) | ~500–800 ảnh (lọc chặt theo Tier 1, gom tối đa `train`) |
| 4 *(bổ sung đêm mưa)* | **MUSES (`night + rain`)** *(tùy chọn nếu tải được)* | Lớp yếu trong **đêm mưa thực tế** (phản chiếu đèn trên mặt đường ướt), cùng nhóm tác giả ACDC | Khớp 100% 19 `trainId` Cityscapes, ảnh `1920×1080` (`16:9`) → resize thẳng `1280×720` | Chỉ lấy các ảnh `night + rain` có chứa lớp yếu (RGB + mask semantic) |

- **Tổng `data_v1`**: `6.500` BDD100K gốc + `~1.800–2.500` ảnh ngoài = **`~8.300–9.000` ảnh train** (dữ liệu ngoài chiếm ~22–28%, đủ kéo lớp yếu và ban đêm mà không làm loãng phân bố gốc của BDD100K).
- **Nguồn chốt loại**:
  - **COCO**: Lệch góc nhìn dashcam và lệch hệ nhãn (`rider`, `pole`, `traffic sign`, `sidewalk`, `terrain`).
  - **Cityscapes gốc**: Checkpoint pretrained đã học Cityscapes sẵn và chủ yếu là ban ngày châu Âu.
  - **IDD**: Đường phố Ấn Độ khác domain BDD100K và ít ban đêm (chỉ làm phương án dự phòng nếu thiếu `rider`/`motorcycle`).

### 3.3. Chuẩn hóa định dạng (khớp 100% `src/datasets.py`)
- **Ảnh**: RGB `.jpg`, kích thước chuẩn `1280×720`. Luôn crop giữ đúng tỉ lệ `16:9` trước khi resize `BILINEAR` (tuyệt đối không kéo giãn ảnh để tránh biến dạng `pole`, `traffic light`, `person`).
- **Mask**: PNG 1 kênh `uint8` (`mode L`), kích thước `1280×720`, giá trị `0–18` và `255` (ignore), resize `NEAREST`, tên file `<source>_<stem>_train_id.png`.
- **Kiểm tra sau chuẩn hóa**: Chạy tương đương `scripts/check_data.py` và `scripts/class_stats.py` trên tập `train_v1` để xác nhận không có `trainId` lỗi và kiểm tra số ảnh từng lớp yếu đã tăng đúng mục tiêu.

### 3.4. Chiến lược Domain Adaptation
- **Không dùng CycleGAN / Diffusion chuyển style ảnh**: Dễ làm mờ hoặc biến dạng vật thể nhỏ (`traffic light`, `pole`, `traffic sign`), gây giảm IoU ngược.
- **Dùng Fine-tune 2 giai đoạn (chính)**:
  1. *Giai đoạn 1 (Joint fine-tune)*: Train trên `train_v1` (BDD100K gốc + dữ liệu ngoài đã lọc) để model học đặc trưng các lớp yếu và ảnh ban đêm.
  2. *Giai đoạn 2 (Target domain adaptation)*: Khởi tạo từ `best.pt` của Giai đoạn 1, fine-tune thêm vài epoch **chỉ trên `splits/train.txt` (BDD100K gốc)** với learning rate thấp hơn 3–5 lần để kéo phân bố model bám sát 100% domain BDD100K.
- *(Tùy chọn)*: Kiểm tra thêm chỉnh sáng/màu nhẹ (hoặc FDA mức nhẹ) nếu phân bố màu giữa bộ ngoài và BDD100K lệch đáng kể.

---

## 4. Pha 2 (`data_v2`): Active Learning có người review trên `BDD100K 100K`

Áp dụng sau khi đã có checkpoint tốt hơn từ `data_v1` (hoặc dùng model mạnh nhất của nhóm để hỗ trợ pre-label):

1. **Tạo tập ứng viên (Candidate Pool) không rò rỉ dữ liệu**:
   - Lấy từ `bdd100k/images/100k/train` (70.000 ảnh cùng camera 1280×720, 0 domain gap) kèm file `bdd100k_labels_images_train.json`.
   - **Loại bỏ tuyệt đối** mọi ID đã có trong `splits/train.txt`, `splits/minival.txt`, `splits/test.txt`.
   - Lọc ảnh thỏa điều kiện: `timeofday` thuộc `night` hoặc `dawn/dusk` (ưu tiên thêm nhóm **`weather == "rainy"`** cho trường hợp **đêm mưa / chiều tối mưa**) **và** có bounding box 2D của các lớp yếu (`train`, `rider`, `motor`, `bike`, `bus`, `traffic light`).
2. **Chọn ảnh khó (Active Learning Query)**:
   - Chạy inference trên tập ứng viên bằng model sau `data_v1` (có thể kết hợp độ bất đồng giữa SegFormer-B0 / B2 / SegMAN-S).
   - Xếp hạng theo độ bất định (entropy trung bình hoặc tỉ lệ pixel dưới ngưỡng confidence, ưu tiên vùng nằm trong bounding box lớp yếu) → chọn top **100–300 ảnh** giá trị nhất cho vòng 1.
3. **Tạo mask nháp (Model-Assisted Pre-labeling)**:
   - Dùng `src/prelabel.py --min-confidence 0.7` từ model mạnh nhất của nhóm để vẽ sẵn phần nền (`road`, `sky`, `building`, `vegetation`, `car`...) và đánh dấu `255` các vùng model không chắc chắn.
   - Với các đối tượng lớp yếu (`train`, `bus`, `rider`, `motorcycle`, `bicycle`, `traffic light`), có thể dùng **SAM (Segment Anything)** với prompt là chính bounding box 2D có sẵn của BDD100K 100K để cắt mask sắc nét trước khi ghép vào mask nháp.
4. **Human-in-the-loop Review**:
   - Thành viên nhóm review mask nháp, tập trung sửa các lớp yếu và vùng bị gắn `255`.
   - Xuất mask chuẩn `1280×720` (`_train_id.png`), đóng gói `m33_al_v2.zip` và tạo `splits/train_v2.txt`.

---

## 5. Giao thức đánh giá và tiêu chí chốt

| Mốc dữ liệu | Thành phần tập train | Tập chọn checkpoint | Tập báo cáo cuối | Tiêu chí đạt |
|---|---|---|---|---|
| `data_v0` | 6.500 BDD100K gốc | `minival` (500) | `test` (1.000) | Mốc đối chứng hiện tại |
| `data_v1` | `data_v0` + ACDC Night + NightCity + Mapillary (lọc) | `minival` (500) | `test` (1.000) | Tăng mIoU `minival`, cải thiện rõ IoU lớp yếu & nhóm tối/đêm trong `diagnosis/timeofday.csv` |
| `data_v2` | `data_v1` + 100–300 ảnh Active Learning (`BDD100K 100K`) | `minival` (500) | `test` (1.000) | Tăng tiếp mIoU `minival` và per-class IoU lớp yếu trước khi mở `test` |

---

## 6. Các bước triển khai tiếp theo trên nhánh `vanh`

1. Viết `scripts/prepare_external_v1.py` để lọc, map nhãn (Mapillary → 19 `trainId`), crop/resize `1280×720` và đóng gói `m33_external_v1.zip` + `manifest_v1.csv`.
2. Cập nhật nhẹ cấu hình dữ liệu/training (`configs/data_v1.yaml` hoặc tham số chọn split train + `--init-from` để fine-tune Giai đoạn 2 từ `best.pt`) mà vẫn giữ nguyên tương thích ngược với các run `data_v0`.
3. Cập nhật notebook Colab/Kaggle để tự động giải nén thêm `m33_external_v1.zip` (nếu bật `data_v1`) vào ổ cục bộ khi train.
4. Sau khi chốt kết quả `data_v1`, viết script lọc `BDD100K 100K` và chấm điểm uncertainty cho Pha 2 (`data_v2`).
