# Thiết kế: 500 ảnh đêm tổng hợp có nhãn (phần của Phu)

Ngày: 2026-12-08. Người làm: Phu. Trạng thái: đã duyệt thiết kế, chờ kế hoạch triển khai.

## 1. Mục tiêu

Team chốt hướng "làm giàu dữ liệu" (họp 2026-12-07). Phần của Phu:

- 500 ảnh **ban đêm**, nhiều `bicycle`, `rider`, `motorcycle`, `traffic sign`, `traffic light`.
- Mỗi ảnh có **mask semantic 19 lớp** đúng hợp đồng `data.md`: trainId 0–18, `255` = ignore, 1280×720, PNG 1 kênh.
- Phong cách khớp BDD100K, vì ảnh được tạo từ chính ảnh BDD.
- Một thành viên khác làm 500 ảnh còn lại theo cùng cách, trên nửa ảnh nguồn còn lại.

Lý do: trong `splits/train.txt` (6500 ảnh) chỉ 614 ảnh có rider, motorcycle hoặc bicycle (> 200 px). Khoảng 21 ảnh trong số đó là ảnh tối (độ sáng trung bình < 60).

Cách đã chọn: **giữ nhãn, đổi ngày→đêm**. Lấy ảnh ban ngày có mask thật, dán thêm xe hai bánh, rồi để SDXL + ControlNet canny vẽ lại thành cảnh đêm. Mask không đổi hình học, nên không phải gán nhãn lại.

Đã loại:
- Text-to-image + pseudo-label: nhãn nhiễu đúng ở các lớp mục tiêu.
- Mask-to-image (ControlNet-seg, SD1.5): phải tải khoảng 2.7 GB, và vật nhỏ hay lệch khỏi mask.

## 2. Ngoài phạm vi

- Train hoặc đánh giá với dữ liệu tổng hợp.
- Sửa `data.md`, `configs/data.yaml`, split dùng chung. Việc này cần team chốt.
- Baseline làm tối bằng gamma/màu. Chỉ là gợi ý cho phần train sau.

## 3. Luồng xử lý

Code đặt ở `scripts/synth_night.py`, một script nhiều bước (subcommand). Mọi bước ghi ra `synth_night/phu/`, thư mục này được thêm vào `.gitignore`. Bước nào đã có kết quả thì bỏ qua (resume được), vì mạng và GPU có thể ngắt giữa chừng.

```
split -> select -> bank -> paste -> night -> qc -> export
```

### 3.1 `split`: chia ảnh nguồn với người kia

- Mỗi id trong `splits/train.txt` thuộc nửa `phu` nếu `int(sha1(id).hexdigest(), 16) % 2 == 0`, ngược lại thuộc nửa `partner`.
- Ghi `synth_night/sources_phu.txt` và `synth_night/sources_partner.txt`, gửi file `partner` cho người kia.
- Không bao giờ dùng `minival.txt` hoặc `test.txt`.

### 3.2 `select`: chọn ảnh nền

Từ nửa `phu`, lấy ảnh thỏa:
- Độ sáng trung bình (ảnh xám thu nhỏ 160×90) ≥ 80, tức là ảnh ban ngày.
- `road` ≥ 15% số pixel.

Loại ảnh có một vùng liền `traffic light` hoặc `traffic sign` > 15000 px. Đó là lỗi nhãn của BDD: cả tán cây, bầu trời hoặc mặt nhà bị gán nhầm là đèn/biển. Trong 550 ảnh đầu của bản xếp hạng cũ có 38 ảnh như vậy.

Xếp hạng theo thứ tự ưu tiên:
1. Có rider, motorcycle hoặc bicycle (> 200 px).
2. Số vùng liền `traffic light` + `traffic sign` có diện tích ≥ 50 px, từ nhiều xuống ít. Không xếp theo tổng pixel, vì tổng pixel kéo các ảnh lỗi nhãn lên đầu.

Ghi toàn bộ danh sách đã xếp hạng vào `synth_night/phu/base.txt`. Các bước sau dùng **550** ảnh đầu. Nếu sau `qc` còn dưới 500 ảnh, lấy tiếp ảnh kế trong danh sách rồi chạy lại `paste`→`qc` cho riêng các ảnh mới.

### 3.3 `bank`: kho cụm xe hai bánh

- Từ ảnh nửa `phu` có xe hai bánh, tìm các vùng liền (8-connected) của tập pixel {rider, motorcycle, bicycle}.
- Giữ cụm thỏa tất cả điều kiện:
  - Diện tích ≥ 1500 px, chiều cao ≥ 40 px.
  - Bbox không chạm mép ảnh.
  - Diện tích / diện tích bbox ≥ 0.3, để loại cụm bị che nhiều hoặc rời rạc.
  - Pixel motorcycle/bicycle chiếm ≥ 25% cụm. Cụm chỉ có người lái, không thấy xe, là mảnh vụn.
  - Trong vành 3 px quanh cụm, pixel person/car/truck/bus/train chiếm ≤ 15%. Cụm sát các vật này thường bị chúng che cắt.
- Mỗi cụm lưu: crop RGB, crop mask (giữ nguyên trainId của từng pixel, ngoài cụm = không dán), id nguồn, bbox gốc.
- Ghi vào `synth_night/phu/bank/`, gồm `.npz` cho mỗi cụm và `bank.jsonl`.
- Bộ lọc tự động vẫn để lọt cụm lỗi nhãn BDD: ô tô gán thành xe hai bánh, mảng mờ không rõ hình, bánh xe cận cảnh khổng lồ, cụm dính cả cột điện. Soát bằng mắt trên sheet các cụm đã dùng (2026-12-09: loại 15/55 cụm). `paste` bỏ các bank id ghi trong `synth_night/phu/bank_reject.txt`. Ảnh đã dán cụm bị loại thì xoá và dán lại.

### 3.4 `paste`: dán xe vào ảnh nền

Mỗi ảnh nền dán `k ∈ {1, 2, 3}` cụm (ngẫu nhiên, seed cố định theo id ảnh). Cụm lấy từ ảnh nguồn khác ảnh nền, lật ngang với xác suất 0.5.

Đặt vị trí:
- Chọn điểm chân `(x, y_new)` ngẫu nhiên trong pixel `road` nằm dưới đường chân trời `y_h = 0.45·H`.
- Scale: `s = (y_new − y_h) / (y_orig − y_h)`, với `y_orig` là đáy bbox gốc.
- Bỏ cả cụm nếu ở ảnh nguồn `h / (y_orig − y_h)` nằm ngoài [0.5, 2]. Khi đó giả định mặt đường phẳng với `y_h` cố định không đúng cho cụm này, và scale sẽ làm xe trông như bay.
- Bỏ vị trí nếu:
  - `s` nằm ngoài [0.5, 2.0], hoặc
  - cụm sau scale tràn mép ảnh, hoặc
  - cụm đè lên pixel person, rider, car, truck, bus, train, motorcycle, bicycle có sẵn quá 20% diện tích.
- Mỗi cụm thử tối đa 50 lần, không được thì bỏ cụm đó.

Dán:
- Sắp cụm từ xa đến gần (y nhỏ trước), để cụm gần đè lên cụm xa.
- Resize: RGB dùng bilinear, mask dùng **nearest**.
- Ghi đè RGB và mask tại các pixel thuộc cụm.

Kết quả: ảnh ngày đã dán và mask, kèm danh sách cụm đã dán (bank id, vị trí, scale, có lật hay không).

### 3.5 `night`: đổi ngày→đêm

- Model: SDXL base 1.0 fp16 (cache HF, `HF_HOME=F:\AI20k\_models\huggingface`) + ControlNet canny SDXL. Pipeline `StableDiffusionXLControlNetImg2ImgPipeline`.
- VAE dùng bản đã cache, có `force_upcast`.
- Đầu vào: ảnh đã dán, kích thước 1280×720. Ảnh được **làm tối trước** (gamma 2.2, nhân 0.5, kênh RGB nhân (0.85, 0.9, 1.1)) rồi mới đưa vào img2img. Canny vẫn lấy từ ảnh ngày. Thử ngày 12-09 trên 3 ảnh:
  - Không làm tối, strength 0.65: ảnh ra vẫn là ban ngày.
  - Không làm tối, strength 0.85: vẫn sáng (độ sáng 93–124) và vẽ thêm vật lạ.
  - Làm tối, strength 0.65: ra cảnh đêm, độ sáng 22–33, hình dạng giữ nguyên.
- Dán xe: thử nới khoảng `h / (y_orig − y_h)` lên [0.4, 2.5] thì lại có cụm khổng lồ và xe bay. Giữ [0.5, 2] và chấp nhận 121/550 ảnh không dán được xe.
- Điều khiển: ảnh canny từ chính ảnh đó (thử làm mờ nhẹ trước khi tìm cạnh).
- Prompt: 4 biến thể, chọn theo `hash(id) % 4`:
  1. Phố đô thị đêm, đèn đường.
  2. Đường ướt sau mưa, phản chiếu đèn.
  3. Ngoại ô thiếu sáng.
  4. Trung tâm có biển hiệu sáng.

  Biến thể nào cũng có: dashcam photo, night, headlights, taillights, lit traffic lights, dark sky.
- Negative prompt: daylight, sun, blue sky, cartoon, illustration, painting, blurry, text, watermark.
- Tham số khởi điểm: strength 0.65, `controlnet_conditioning_scale` 0.7, 25 step, guidance 6.0, seed cố định theo id.
- **Thử trước**: chạy 10 ảnh, ghép contact sheet ngày|đêm|overlay mask, gửi Phu duyệt. Chỉnh tham số xong mới chạy cả lô.
- Nếu canny giữ cả bóng nắng ban ngày trong ảnh đêm: đổi sang ControlNet depth. Hỏi Phu trước khi tải.

Tải về trước khi chạy:
- Phần unet SDXL còn thiếu, khoảng 330 MB, bằng `hf_segdl.py`.
- Một ControlNet canny SDXL, khoảng 0.3–0.6 GB.

Phải liệt kê dung lượng chính xác và hỏi Phu trước khi tải.

### 3.5b Set thứ hai `phu_dark`: đêm đen hẳn (thêm ngày 2026-12-08)

Phu duyệt set `phu` nhưng muốn thêm 500 ảnh đêm tối hơn. Các bước giống set `phu`, chạy với `--set phu_dark`. Đầu ra ở `synth_night/phu_dark/`, ảnh tên `phu_dark_XXXX`.

- Đo trên BDD train: 225 ảnh có độ sáng < 50, trung vị 27.4, màu trời trung vị RGB (18, 16, 15). Ảnh set `phu` có độ sáng 25.8, tức tương đương, nhưng trời xanh (54, 79, 117). Vì thế ảnh trông như chạng vạng.
- Ảnh nền: lấy các ảnh tiếp theo trong `phu/base.txt`, bỏ những ảnh set khác đã dùng. Kho cụm và `bank_reject.txt` dùng chung với set `phu`.
  - Các ảnh này không có xe hai bánh sẵn. Vì vậy nếu các cụm bốc ngẫu nhiên không đặt được, `paste` thử lần lượt các cụm còn lại cho đến khi đặt được một cụm.
  - Kết quả: 550/550 ảnh có ít nhất một cụm.
- Ảnh đầu vào cho img2img:
  - Gamma 2.2, nhân 0.6, kênh RGB nhân (1.0, 0.92, 0.82) để có tông ấm.
  - Pixel `sky`, cùng pixel `vegetation` sáng (trời lọt qua lá), được thay bằng RGB tuyến tính (0.05, 0.045, 0.04). Mask trời được nở 9 px rồi làm mờ 7 px để không còn viền sáng quanh mái nhà và cây.
  - Cạnh canny trong vùng trời bị xoá, vì mây sẽ kéo trời sáng trở lại.
- Prompt thêm "pitch black night sky, street lamps switched on, headlight glare, high ISO noise". Negative thêm "dusk, twilight, blue hour, sunset".
- Thử trên 4 ảnh (strength 0.65, cond 0.7):

  | Cách làm | Độ sáng | Ghi chú |
  |---|---|---|
  | Nhân 0.2–0.3, trời đen, mask trời làm mờ 31 px | 5–14 | Quá tối, có viền sáng quanh cây/mái |
  | Nhân 0.45, ấm hoặc lạnh | 9–17 | Tông ấm và lạnh cho kết quả gần như nhau |
  | **Nhân 0.6, tông ấm** | **11–23** | Trời khoảng (12, 12, 10). Chọn cách này |

### 3.6 `qc`: lọc

Cho mỗi ảnh đêm:
- Độ sáng trung bình phải < 70. Ảnh không đủ tối thì loại.
- Chạy B2 (`segformer_b2__gpu_12g__PHU`, `load_run` + `predict` của `src/evaluate.py`, không TTA), tính mIoU giữa dự đoán và mask, chỉ trên các lớp có trong mask.
- Xếp theo mIoU, loại các ảnh điểm thấp nhất cho tới khi còn **500**. Lý do: điểm thấp thường là ảnh bị trôi hình dạng.
- Ghi điểm vào provenance. Làm contact sheet có overlay để Phu soát bằng mắt. Ảnh Phu loại tay sẽ được thay bằng ảnh kế tiếp trong danh sách xếp hạng.

### 3.7 `export`: đầu ra

```
synth_night/
├── sources_phu.txt
├── sources_partner.txt
└── phu/
    ├── images/phu_night_0000.jpg            # 1280×720, JPEG quality 95
    ├── labels/phu_night_0000_train_id.png   # uint8 trainId, 255 = ignore
    ├── provenance.jsonl                     # 1 dòng/ảnh
    └── sheets/                              # contact sheet để soát
```

Mỗi dòng `provenance.jsonl` gồm: tên ảnh, id ảnh nền, danh sách cụm đã dán (bank id, id nguồn, vị trí, scale, có lật hay không), prompt, negative prompt, seed, tham số, model id + revision, độ sáng, mIoU QC.

Tên file theo layout `configs/data.yaml` (`<stem>.jpg` ↔ `<stem>_train_id.png`), để sau này đọc được bằng `make_dataset` mà không phải sửa code.

## 4. Kiểm thử

Thêm test vào `tests/test_core.py`, chạy bằng `PYTHONIOENCODING=utf-8 python -m tests.test_core`:

- Hàm dán (thuần numpy):
  - Mask sau khi dán có đúng trainId của cụm tại các pixel được dán, mọi pixel khác giữ nguyên.
  - Mask chỉ chứa giá trị trong {0..18, 255}.
  - Scale theo y đúng công thức.
- Hàm chia `split`:
  - Hai nửa không giao nhau, hợp lại đủ `train.txt`.
  - Chạy lại cho cùng kết quả.

Kiểm tra cuối:
- Đủ 500 cặp ảnh/mask, cùng kích thước 720×1280.
- Không id nguồn nào nằm trong `minival.txt` hoặc `test.txt`.

## 5. Rủi ro

- **Diffusion vẽ thêm chi tiết nhỏ** (người, xe, biển) không có trong mask, gây nhiễu nhãn nhẹ. QC bằng B2 chỉ bắt được trôi lớn, phần còn lại phải soát bằng mắt.
- **Cụm xe bị dùng lại nhiều lần**: kho khoảng vài trăm cụm cho khoảng 1000 lượt dán, có lật và scale khác nhau.
- **Đường chân trời cố định 0.45·H** sai với ảnh dốc hoặc góc camera lệch, nên scale có thể không thật. Lỗi này lộ ra khi soát contact sheet.
- **Ngưỡng ngày/đêm theo độ sáng chỉ là ước lượng**, chưa đối chiếu với `timeofday` của BDD.
- **Thời gian**: ước tính 10–20 s/ảnh, khoảng 2–3 giờ cho 550 ảnh, chưa tính lần thử.
