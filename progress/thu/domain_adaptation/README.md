# progress/thu/domain_adaptation: bổ sung dữ liệu từ dataset ngoài (class thiểu số, ảnh đêm)

Phạm vi: README §0.4. Kết quả: **520 ảnh** có nhãn segmentation, chuẩn 19 class BDD100K, 1280×720, chia 3 lô.

> **Dữ liệu (ảnh + mask, không commit):** [Drive M33](https://drive.google.com/drive/folders/1j9E6ts-U6Wfxj6iy1yN2wQbA68aChtdI?usp=sharing): `M33_Thu_B02_NightCity.zip`, `M33_Thu_B03_COCO.zip`, `M33_Thu_B04_DarkZurich.zip`, `SHA256SUMS.txt`. Giải nén ở gốc repo để có `added_data/B0x/`.
>
> **Trạng thái (2026-12-09):** B02–B04 đã tự QC (520/520 cặp đạt kiểm máy), **chờ Hương QC**. Chưa Release, chưa dùng để train.
>
> **Quan hệ với lô B01 (copy-paste, 2026-12-07):** B01 **giữ nguyên**, không bị sửa. Các lô ở đây nối tiếp mã lô (B02–B04) và nằm trong thư mục con riêng, để không đụng các file của B01 (`progress/thu/README.md`, `PROGRESS.md`, `data_manifest.csv`). Manifest của các lô này là `progress/thu/domain_adaptation/data_manifest.csv`, cùng cột với README §0.4. Khi gộp vào `progress/thu/data_manifest.csv` chung (README §0.4, quy tắc 5), chỉ cần nối 520 dòng này vào sau 500 dòng B01.

| Lô | Nguồn | Ảnh | Đêm | Tài liệu |
|---|---|---|---|---|
| B02 | NightCity | 260 | 260 | [batches/B02.md](batches/B02.md) |
| B03 | COCO 2017 panoptic | 238 | 104 | [batches/B03.md](batches/B03.md) |
| B04 | Dark Zurich val | 22 | 22 | [batches/B04.md](batches/B04.md) |

## Cấu trúc

```
progress/thu/domain_adaptation/
├── PROGRESS.md                 nhật ký
├── data_manifest.csv           1 dòng/ảnh, đủ cột README §0.4 (+ mask_file, mask_sha256)
├── batches/B0x.md              mục tiêu, phương pháp, thống kê, hạn chế của từng lô
├── label_mapping/              bảng ánh xạ nhãn + luật R1 (rider)
├── qc_self/                    tự QC: SELF_QC_REPORT.md, qc_auto.csv, rejected.csv, selection_log.json, bdd_seg_phash.csv
├── stats/                      class_pixel_stats.csv, images_per_class.csv
├── vis/                        B0x_samples.jpg (ảnh + overlay), class_pixel_share.png
├── al/                         al_features.csv + README (cách đưa vào train và Active Learning)
└── scripts/                    toàn bộ code tái lập
added_data/B0x/{images,labels}/   ảnh và mask (KHÔNG commit → Drive, link ở đầu file)
external_raw/                   dữ liệu nguồn tải về (KHÔNG commit)
```

## Tái lập (Windows, Python 3.11)

```bash
uv venv .venv --python 3.11 && uv pip install --python .venv/Scripts/python.exe numpy pillow opencv-python-headless pycocotools imagehash pandas matplotlib requests tqdm gdown
# nguồn (đặt trong external_raw/): COCO annotations_trainval2017.zip + panoptic_annotations_trainval2017.zip (images.cocodataset.org),
#   NightCity images + labels (Google Drive, link trên trang dự án), Dark_Zurich_val_anon.zip (data.vision.ee.ethz.ch)
python progress/thu/domain_adaptation/scripts/build_bdd_phash.py                 # chỉ mục chống rò rỉ (10 000 ảnh BDD seg)
python progress/thu/domain_adaptation/scripts/prepare_nightcity.py --n 260 --batch B02
python progress/thu/domain_adaptation/scripts/prepare_coco.py --n 240 --batch B03   # tải ảnh COCO + tra tác giả Flickr
python progress/thu/domain_adaptation/scripts/prepare_darkzurich.py --batch B04
python progress/thu/domain_adaptation/scripts/qc_check.py                         # tự QC, ghi qc_self/<lô>/qc_auto.csv
python progress/thu/domain_adaptation/scripts/finalize_batches.py                 # đặt tên, manifest, thống kê, vis, al_features
python progress/thu/domain_adaptation/scripts/verify_final.py                     # kiểm bước 1 trên bản cuối
```

Các bước chọn ảnh đều tất định (sắp theo điểm, không dùng số ngẫu nhiên); ảnh minh họa dùng seed 0.

## Trích dẫn nguồn (bắt buộc theo license)

- X. Tan, K. Xu, Y. Cao, Y. Zhang, L. Ma, R. W. H. Lau, "Night-time Scene Parsing with a Large Real Dataset," IEEE TIP, 2021.
- C. Sakaridis, D. Dai, L. Van Gool, "Guided Curriculum Model Adaptation and Uncertainty-Aware Evaluation for Semantic Nighttime Image Segmentation," ICCV, 2019.
- T.-Y. Lin et al., "Microsoft COCO: Common Objects in Context," ECCV, 2014; A. Kirillov et al., "Panoptic Segmentation," CVPR, 2019.
