# M33 — Fine-tune Semantic Segmentation Model

Fine-tune một model semantic segmentation bằng ảnh và mask semantic gốc BDD100K, rồi đo mức thay đổi mIoU và per-class IoU từ baseline đến pilot.

| Mục | Nội dung |
|---|---|
| Mã đề | M33 · Catalogue mở rộng · Chủ đề gốc: Model Training · Mức độ: Nâng cao |
| Bài toán trên nhánh `vanh` | Fine-tune SegFormer-B0 trên mask semantic có sẵn của BDD100K |
| Input | Ảnh RGB dashcam 1280×720 |
| Output của model | Mask 1280×720, mỗi pixel thuộc 1 trong 19 class (mục 2.2) |
| Sản phẩm nộp | (1) Model checkpoint, (2) mIoU report, (3) Visualization |
| Chỉ số (baseline → pilot) | mIoU, per-class IoU |

> **Nguồn nhãn:** Dùng mask gốc của bộ BDD100K semantic segmentation theo quyết định trong `data.md` của nhóm.

## Kết quả nhánh `vanh` (SegFormer-B0, v0–v8)

Test BDD100K tăng từ **44,31%** (zero-shot) lên **60,11%** mIoU (v6, Stage 2). Đọc nhanh ở [SUMMARY.md](progress/vietanh/SUMMARY.md); báo cáo đầy đủ ở [MODEL_REPORT.html](progress/vietanh/MODEL_REPORT.html) (tải về rồi mở bằng trình duyệt).

---

## Chạy trên Colab (nhánh vanh)

Luồng báo cáo nhóm được ghi trong [tiến độ Việt Anh](progress/vietanh/PROGRESS.md). Dùng gói code mới khi chạy notebook từ Drive. Sau Bước 6B và Bước 8, lịch sử và Markdown từng run nằm trong `progress/vietanh/` cạnh thư mục checkpoints. File `metrics_test.json` có thêm pixel mAP. `benchmark.json` lưu độ trễ, FPS, bộ nhớ và cấu hình đo. Bật `FLIP_TTA` ở Bước 8 để đo thêm test lật ngang.

Mở [notebook Colab](https://colab.research.google.com/github/chuphu2004/Fine-tune-Semantic-Segmentation-Model/blob/vanh/notebooks/colab_train.ipynb), chọn GPU rồi sửa ô cấu hình Drive. Nhánh này dùng SegFormer-B0 Cityscapes cho cả baseline và pilot. Các run lưu riêng dưới `MyDrive/M33/vanh/bdd100k/<layout>/`, với checkpoint và kết quả ở hai thư mục khác nhau.

Nếu repo riêng tư, tải gói code `m33-vanh-code.zip` đã dùng trên Kaggle lên `MyDrive/M33/`. Bước 2 ưu tiên gói này. Bạn cũng có thể mở file `notebooks/colab_train.ipynb` từ máy trong Colab.

1. Giữ `DATA_SOURCE = "auto"` và `DATA_LAYOUT = "kaggle"`. Notebook dùng ZIP trên Drive nếu có sẵn, hoặc tải thẳng bản Kaggle version 2 vào Colab nếu chưa có. Bản tải khoảng 8,2 GB, chỉ giải nén ảnh và mask segmentation phục vụ train và đánh giá. Chọn `DATA_LAYOUT = "official"` nếu Drive đã có hai ZIP `bdd100k_images_10k.zip` và `bdd100k_sem_seg_labels_trainval.zip`.
2. Chạy bước kiểm tra dữ liệu. Script đối chiếu ID của ảnh và mask gốc với split chung để xác nhận bản tải tương thích.
3. Xem phân tích dữ liệu và baseline minival trước khi bật `RUN_TRAIN`. Mỗi run có `last.pt` để resume và `best.pt` được chọn theo mIoU minival. Giữ cùng tên run, đường dẫn và mask khi chạy tiếp.
4. Xem bảng mIoU của hai run và IoU từng lớp ngay trong notebook. Hai bảng cũng được lưu thành `pilot_minival.csv` và `pilot_minival_per_class.csv`. Khi đã chốt pilot, bật `FINAL_TEST` để đo baseline và pilot được chọn trên test, tạo benchmark và gói ZIP chứa kết quả. Giữ `FINAL_TEST = False` khi chỉ muốn xem lại bảng test đã lưu. Khi giải nén ZIP vào repo, dữ liệu nằm dưới `results/`. Checkpoint vẫn ở Drive.

Ô fine-tune cập nhật thanh tiến độ của smoke test và từng run, gồm số bước, giây mỗi bước và thời gian train còn lại ước tính. Kết quả minival và thời điểm ghi checkpoint được in riêng.

### Phân tích dữ liệu trước khi fine-tune

Bộ BDD100K có mask gốc cho 19 lớp và dùng cùng thứ tự trainId với checkpoint Cityscapes. Đây là điều kiện để giữ nguyên head khi fine-tune. Trên split train, các lớp như mặt đường và bầu trời chiếm nhiều pixel, còn xe đạp, người đi xe và tàu hỏa có ít pixel. `scripts.class_stats` xuất tỉ lệ pixel, số ảnh chứa từng lớp ở train và minival, tỉ lệ ignore và ảnh overlay. Các lớp có ít ảnh minival cần được đọc cùng số lượng mẫu khi so IoU.

### Chẩn đoán lần đầu và thí nghiệm crop

Hai run cũ (8.000 bước) so sánh CE và Weighted CE, đạt 49,83% và 48,19% mIoU minival. Với checkpoint CE, precision/recall của đèn giao thông là 67,78%/21,27%, của cột là 63,81%/31,90%, của tàu hỏa là 0%/0%. Đèn thường bị gán thành tòa nhà hoặc bầu trời. Trên ảnh test `7ed0f644-ac730001`, bản đồ lỗi hiển thị vùng ca-pô màu đen (ignore).

Bước 5B dùng lại CE lần đầu. Ô này xuất precision, recall, lớp nhầm nhiều nhất, ảnh minh họa, độ phủ đèn sau crop và IoU theo thời điểm vào `<run>/diagnosis/`. Metadata lấy từ ZIP Kaggle sẵn trong phiên hoặc đường dẫn JSON/ZIP nhập trong ô; ảnh thiếu metadata thuộc nhóm `unknown`. Đọc điểm từng nhóm cùng số ảnh và IoU từng lớp.

Ở Bước 6A, chỉnh trực tiếp epoch, batch GPU và số lượt tích lũy. Notebook Colab đặt 20 epoch cho thí nghiệm tiếp theo, 4 ảnh/lượt, tích lũy 2, tương ứng 813 bước/epoch trên 6.500 ảnh (bước cuối epoch tích lũy phần còn lại). Cả hai run dùng CE, cùng seed 42, backbone LR 6e-5 và head LR 6e-4. Run cải tiến có xác suất 50% chọn crop chứa một pixel đèn khi mask sau resize còn đèn. Mỗi epoch chấm minival, chọn best.pt theo mIoU chung. Bước 7 hiển thị IoU từng lớp và chênh lệch; các báo cáo mới nằm trong `benchmark_crop_e<E>_b<B>_a<A>/`.

### Các thành phần

| Thư mục | Nội dung |
|---|---|
| `configs/` | Layout BDD100K Kaggle và ZIP chính thức, SegFormer-B0 Cityscapes và profile Colab GPU FP16. |
| `splits/` | 6.500 ID train, 500 minival, 1.000 test và 24 ảnh visualization. Danh sách lấy nguyên từ split chung của nhóm tại commit `ad94b91`. |
| `scripts/` | Chuẩn bị ZIP, kiểm tra dữ liệu, thống kê lớp và tổng hợp benchmark. |
| `src/` | Dataset, augmentation, train, resume, metric, đánh giá, biểu đồ và sinh mask pre-label. |
| `notebooks/` | Điều phối các bước trên Colab và xuất ZIP kết quả. |

Ví dụ CLI bên dưới tái hiện cặp thí nghiệm loss cũ. Để chạy cặp crop mới, dùng Bước 6A–6B trên Colab. Để chạy từng bước bằng CLI từ root repo, cài `requirements.txt` và dùng PyTorch CUDA 2.6 trở lên. Đặt `M33_DATA_ROOT`, `M33_RESULTS_DIR` và `M33_CHECKPOINT_DIR` theo thư mục của bạn.

```bash
python -m scripts.check_data --n-masks 500
python -m scripts.class_stats
python -m src.evaluate --model configs/models/segformer_b0.yaml --pretrained-only --split minival
python -m src.train --smoke
EPOCHS=10
RUN_A=segformer_b0__colab_free__vanh_ce__${EPOCHS}epochs
RUN_B=segformer_b0__colab_free__vanh_weighted_ce__${EPOCHS}epochs
python -m src.train --run-name "$RUN_A" --epochs "$EPOCHS"
python -m src.train --model configs/models/segformer_b0_weighted.yaml --run-name "$RUN_B" --epochs "$EPOCHS"
python -m scripts.select_pilot --vary loss --pilots "$RUN_A" "$RUN_B"
```

Sau khi chốt pilot, lấy tên run ở trường `winner` trong `pilot_selection.json` để điền vào biến `PILOT`.

```bash
BASELINE=segformer_b0__zeroshot
PILOT="$RUN_A"  # Đổi thành "$RUN_B" nếu bảng minival chọn run B.
python -m src.evaluate --model configs/models/segformer_b0.yaml --pretrained-only --split test
python -m src.evaluate --run-name "$PILOT" --split test
python -m src.visualize --compare "$BASELINE" "$PILOT"
python -m scripts.update_leaderboard --pilots "$PILOT"
```

IoU trong JSON và CSV nằm trong khoảng 0–1. `delta_vs_baseline` là chênh lệch tuyệt đối trên cùng thang đo.

## Chạy trên Kaggle (nhánh vanh)

1. Tạo Kaggle Notebook và import [kaggle_train.ipynb](notebooks/kaggle_train.ipynb). Trong Settings bật Internet và chọn GPU. Từ repo trên nhánh `vanh`, chạy `git archive --format=zip --prefix=m33-vanh-code/ -o ../m33-vanh-code.zip HEAD src scripts configs splits requirements.txt results/segformer_b0__colab_free__vanh_ce__8000step/diagnosis/classes.csv`. Upload ZIP thành Kaggle Dataset riêng tư và gắn bằng Add Input để notebook đọc code. Notebook hiển thị tên GPU thực tế ở Bước 2.
2. Dùng Add Input để gắn [BDD100K của solesensei](https://www.kaggle.com/datasets/solesensei/solesensei_bdd100k). Notebook đọc ảnh và mask trực tiếp trong `/kaggle/input`.
3. Chạy các ô theo thứ tự. Bước 6A chỉnh epoch, batch size và tích lũy gradient. Bật `RUN_TRAIN` ở Bước 6B để chạy hai cấu hình. Xem bảng minival trước khi bật `FINAL_TEST`.
4. Kết quả và checkpoint nằm trong `/kaggle/working/m33/`. Lưu phiên bản có output bằng Save Version. Ở phiên mới, gắn output đã lưu bằng Add Input rồi điền `PREVIOUS_OUTPUT` ở ô đầu, trỏ tới thư mục có cả `results/` và `checkpoints/`. Dùng cùng cấu hình để tiếp tục từ `last.pt`.
5. Để phân tích checkpoint CE cũ từ Colab, có thể gắn hai thư mục kết quả/checkpoint cũ theo cùng cấu trúc. Nếu chưa mang checkpoint qua, Bước 5B vẫn hiển thị bảng chẩn đoán đã lưu trong repo.

### Dùng checkpoint để pre-label

```bash
python -m src.prelabel --run-name "$PILOT" \
  --images /content/demo.jpg --output /content/predicted_masks
```

Lệnh xuất PNG một kênh theo kích thước ảnh gốc. Có thể dùng `--min-confidence` để chuyển pixel có điểm thấp thành 255 trước khi người gán nhãn review. Giữ cả `best.pt` và `config.yaml` khi mang model sang môi trường khác. Có thể thêm `--device cpu` để thử inference trên máy cá nhân.

---

## 1. Phạm vi

**Trong phạm vi**
- Fine-tune 1 model segmentation pretrained trên 6.500 ảnh và mask semantic gốc BDD100K.
- Đánh giá trên tập `val` chính thức của BDD100K seg (1000 ảnh, có ground truth).
- So sánh baseline và pilot bằng mIoU và per-class IoU.
- Visualization so sánh: ảnh gốc, ground truth, baseline, pilot.

**Ngoài phạm vi**
- Instance segmentation, panoptic, lane, drivable area, object detection.
- Nộp kết quả lên eval server BDD100K (tập `test` không có mask).
- Train từ đầu (from scratch).

---

## 2. Dữ liệu

Nguồn: Kaggle [`solesensei/solesensei_bdd100k`](https://www.kaggle.com/datasets/solesensei/solesensei_bdd100k).
Dữ liệu chỉ để local, **không commit** lên repo (đã chặn trong `.gitignore`).

### 2.1 Kiểm kê: dùng được và không dùng được

Đã kiểm tra trực tiếp trên bản tải về (đếm file, đối chiếu tên ảnh ↔ mask, đọc pixel mask).

| Đường dẫn | Nội dung | Số lượng | Quyết định | Lý do |
|---|---|---|---|---|
| `bdd100k_seg/bdd100k/seg/images/{train,val}/` | Ảnh JPG 1280×720 | 7000 / 1000 | **Dùng** | Ảnh chính của bài |
| `bdd100k_seg/bdd100k/seg/labels/{train,val}/` | Mask `<id>_train_id.png`, PNG 1 kênh (mode `L`), giá trị 0–18 và 255 | 7000 / 1000 | **Dùng** | Ground truth. Khớp 1-1 với ảnh, không thiếu file nào |
| `bdd100k_seg/bdd100k/seg/color_labels/{train,val}/` | Mask màu `<id>_train_color.png` | 7000 / 1000 | Chỉ để xem | Không train trên mask màu. Dùng làm ví dụ minh họa cho guideline và visualization |
| `bdd100k_seg/bdd100k/seg/images/test/` | Ảnh JPG | 2000 | Chỉ để demo | Không có mask, không đo được IoU |
| `bdd100k/bdd100k/images/10k/` | Ảnh JPG | 10000 | **Không dùng** | Bản trùng của `seg/images`. 10 ảnh lệch tên so với bản seg. Ảnh test bị chia vào `testA/testB/trainA/trainB` không rõ nghĩa |
| `bdd100k/bdd100k/images/100k/` | Ảnh JPG (train 70k / val 10k / test 20k) | 100000 | **Không dùng để train có giám sát** | Không có mask semantic. Chỉ 3430 ảnh trùng với `seg/train`, 0 ảnh trùng với `seg/val`. |
| `bdd100k_labels_release/bdd100k/labels/bdd100k_labels_images_{train,val}.json` | Box detection, polyline lane, polygon drivable area, attribute ảnh (`weather`, `scene`, `timeofday`) | 1.45 GB / 208 MB | **Không dùng làm ground truth** | Không phải mask semantic 19 class. Tùy chọn: lấy attribute cho 3430 ảnh train trùng tên để phân tích lỗi theo điều kiện |

Các thư mục con `trainA/trainB/testA/testB` trong `images/100k` là cách chia của người đăng Kaggle, không phải split chính thức của BDD100K. Tổng số ảnh mỗi split vẫn khớp split chính thức (70k/10k/20k).

### 2.2 Danh sách class

Mask dùng train ID theo chuẩn 19 class của Cityscapes. Giá trị `255` là pixel bị bỏ qua (ignore) khi train và khi đo.

Tỉ lệ pixel lấy mẫu trên 400 mask (300 mask train chọn ngẫu nhiên với seed 0, cộng 100 mask val đầu tiên):

| ID | Class | % pixel | | ID | Class | % pixel |
|---|---|---|---|---|---|---|
| 0 | road | 22.38 | | 10 | sky | 18.13 |
| 1 | sidewalk | 1.98 | | 11 | person | 0.27 |
| 2 | building | 13.13 | | 12 | rider | 0.01 |
| 3 | wall | 0.43 | | 13 | car | 8.06 |
| 4 | fence | 0.72 | | 14 | truck | 1.34 |
| 5 | pole | 0.90 | | 15 | bus | 0.57 |
| 6 | traffic light | 0.10 | | 16 | train | 0.02 |
| 7 | traffic sign | 0.39 | | 17 | motorcycle | 0.02 |
| 8 | vegetation | 12.96 | | 18 | bicycle | 0.01 |
| 9 | terrain | 0.99 | | 255 | ignore | 17.56 |

Lưu ý:
- Dữ liệu mất cân bằng mạnh. `rider`, `train`, `motorcycle`, `bicycle` mỗi class chiếm ≤ 0.02% pixel. IoU của các class này sẽ thấp và dao động nhiều, nên báo cáo riêng thay vì chỉ nhìn mIoU.
- Pixel `255` chiếm khoảng 17.6%. Không tính các pixel này vào loss và metric.

---

## 3. Split và định dạng mask

- Train dùng 6.500 cặp ảnh và mask gốc trong `splits/train.txt`.
- Minival dùng 500 cặp từ train BDD100K để chọn checkpoint. Test dùng 1.000 cặp từ val BDD100K để báo cáo cuối.
- Mask gốc là PNG một kênh `uint8` ở 1280×720. Pixel 0–18 là trainId và 255 được bỏ qua khi tính loss và IoU.
- Mask do lệnh pre-label sinh là đầu ra demo. Run BDD100K đọc nhãn từ thư mục mask gốc đã khai báo trong config.

---

## 4. Thí nghiệm: baseline → pilot

| Run | Model | Dữ liệu train | Đánh giá trên |
|---|---|---|---|
| **Baseline** | Model pretrained trên Cityscapes, không fine-tune | — | `seg/val` (1000 ảnh) |
| **Pilot** | Cùng model, fine-tune | 6.500 ảnh và mask gốc từ `splits/train.txt` | `seg/val` (1000 ảnh) |

- Model đề xuất (chốt khi họp): SegFormer, checkpoint [`nvidia/segformer-b0-finetuned-cityscapes-1024-1024`](https://huggingface.co/nvidia/segformer-b0-finetuned-cityscapes-1024-1024). Lý do: model này dùng cùng 19 class Cityscapes với BDD100K, nên baseline chạy được ngay mà không cần đổi lớp output.
- Không train và không chọn checkpoint trên `seg/val`. Dùng `splits/minival.txt` chung của nhóm để chọn checkpoint và hyperparameter.
- Ghi lại cho mỗi run: model, số ảnh train, số epoch, learning rate, batch size, input size, seed.

---

## 5. Cách đo

- Cộng dồn một confusion matrix 19×19 trên toàn bộ 1000 ảnh `seg/val`. Không tính IoU từng ảnh rồi lấy trung bình.
- Đo ở độ phân giải gốc 1280×720. Nội suy logits bằng bilinear về 1280×720 trước khi lấy argmax và tính IoU.
- Bỏ mọi pixel có ground truth bằng `255`.
- `IoU_c = TP_c / (TP_c + FP_c + FN_c)`.
- `mIoU` = trung bình `IoU_c` của 19 class.

---

## 6. Sản phẩm đầu ra

| Sản phẩm | Nội dung |
|---|---|
| Model | Checkpoint của pilot. File lớn hơn 100 MB không commit, ghi link tải trong report |
| mIoU report | Bảng per-class IoU của baseline, pilot (và tham chiếu nếu có), cột chênh lệch, mIoU, cấu hình mỗi run |
| Visualization | Lưới ảnh gốc / ground truth / baseline / pilot trên cùng một bộ ảnh `seg/val` cố định, cộng vài ảnh `seg/images/test` để demo. Tô màu bằng bảng màu của `color_labels` |

---

## 7. Cấu trúc thư mục data (local)

```
Fine-tune-Semantic-Segmentation-Model/
├── bdd100k_seg/bdd100k/seg/          # dùng: images/, labels/, color_labels/
├── bdd100k/bdd100k/images/{10k,100k}/ # không dùng (xem 2.1)
└── bdd100k_labels_release/            # không dùng làm ground truth (xem 2.1)
```

Giải nén bản Kaggle vào thư mục gốc của repo để có đúng các đường dẫn trên.

---

## 8. License

- Code trong repo: [MIT](LICENSE).
- Dữ liệu BDD100K không nằm trong repo và không thuộc license MIT ở trên. Dataset có điều khoản sử dụng riêng của nhóm phát hành. Đọc điều khoản tại [bdd100k.com](https://bdd100k.com) trước khi dùng hoặc chia sẻ lại dữ liệu.
