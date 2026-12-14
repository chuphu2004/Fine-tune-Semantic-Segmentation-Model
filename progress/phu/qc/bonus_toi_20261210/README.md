# QC data bổ sung — phần buổi tối (`toi`), 2026-12-10

Nguồn: `data_bonus-20261210T092314Z-1-001.zip` (teammate gom), chỉ phần `data_bonus/toi/`: 3452 cặp ảnh–mask.
QC tự động theo mục 0.4–0.5 và 3.1 của `README.md` (nhánh `main`), sau đó người QC (Phú) duyệt trên CVAT local qua 4 vòng.

**Kết quả: giữ 2707, bỏ 745.** Mask cuối (370 mask đã sửa) đã đồng bộ vào data trong repo theo cấu trúc của Nam
(nhánh `LuuNam`): `data_bonus/toi/label/` và `data_bn_fn1/` (metadata + manifest cập nhật). Drive
[`data_bonus`](https://drive.google.com/drive/folders/1Yv6_VoQ064wlo0TnrPEdlkktuCjyd1cs): xem `toi/qc_sync_phu_20261211/`.

- Bản cuối riêng phần `toi` (chỉ 2707 ảnh giữ): `bonus_toi_final_20261210.zip` (464 MB, local của Phú),
  SHA-256 `f43c1f2f4ad0df0f608a3994e0fc0d21d3edfbae4ddd2746c8b27d5bdb5e9196`.
- `mask_sha256` trong `metadata.csv` / `kept.csv`: mask không sửa (`mask_changed = 0`) là đúng file gốc của teammate (cùng
  sha256 với `data_bonus/toi/label/`). Bản trước (commit `ee6360d`) ghi hash của PNG ghi lại nên lệch 1069 ảnh dù pixel giống
  hệt; đã sửa.

| Nguồn | Tổng | Giữ | Trong đó mask đã sửa | Bỏ |
|---|---|---|---|---|
| `acdc_night` | 368 | 365 | 365 | 3 |
| `add_B02` | 279 | 0 | 0 | 279 |
| `add_B03` | 227 | 1 | 1 | 226 |
| `add_B04` | 100 | 0 | 0 | 100 |
| `enrich_iddaw` | 39 | 39 | 1 | 0 |
| `enrich_nightcity` | 39 | 39 | 0 | 0 |
| `m33_p01` | 48 | 48 | 0 | 0 |
| `m33_p02` | 62 | 62 | 0 | 0 |
| `m33_p03` | 46 | 2 | 0 | 44 |
| `m33_p04` | 33 | 28 | 0 | 5 |
| `m33_p05` | 61 | 61 | 0 | 0 |
| `m33_p06` | 62 | 62 | 0 | 0 |
| `m33_p07` | 84 | 1 | 0 | 83 |
| `m33_p08` | 4 | 4 | 0 | 0 |
| `nightcity` | 1000 | 995 | 3 | 5 |
| `phu_dark` | 500 | 500 | 0 | 0 |
| `phu_night` | 500 | 500 | 0 | 0 |
| **Tổng** | **3452** | **2707** | **370** | **745** |

## File

- `metadata.csv`: tổng hợp, mỗi ảnh một dòng (đủ 3452). `status` = `kept` / `deleted`; `sha256` (ảnh); `mask_sha256` (mask cuối
  trong zip, chỉ ảnh giữ); `auto_qc_verdict` / `auto_qc_reasons` (vòng QC tự động); `auto_fix` (sửa tự động, số pixel đổi theo luật);
  `mask_changed` (1 = mask cuối khác mask gốc của teammate); `del_group` / `del_reason` (ảnh xoá); `cvat_task`.
- `note_del.md`: ghi chú ảnh bị xoá theo nhóm lý do, kèm danh sách tên ảnh.
- `kept.csv` / `deleted.csv`: tách từ `metadata.csv` (cùng cột), chỉ ảnh giữ / chỉ ảnh xoá.
- `auto_qc_round1.csv`: kết quả QC tự động cho cả 3452 ảnh (`scripts/qc_bonus_night.py verdict`).

## Quy trình

1. **QC tự động** (`scripts/qc_bonus_night.py score|pred|verdict`): định dạng ảnh/mask, trùng sha256, rò rỉ minival/test (dHash +
   tương quan thumbnail), ảnh ngày lẫn vào (độ sáng + độ sáng vùng trời), độ khớp mask với SegFormer-B2
   (`segformer_b2__gpu_12g__PHU`), ignore, bỏ sót / sai lớp ở traffic light, traffic sign, person. Ngưỡng hiệu chỉnh trên 34 ảnh đêm
   của BDD minival (nhãn tin cậy). Kết quả: pass 2399 / review 1045 / reject 8.
2. **Duyệt vòng 1 trên CVAT** (mọi ảnh, kể cả ảnh bị loại): sửa tay 8 ảnh reject (giữ cả 8); phát hiện khe ignore giữa các vùng,
   quầng đèn gán vegetation, đường ray gán road, 1 ảnh mang nhãn của ảnh khác.
3. **Sửa tự động** (`scripts/fix_bonus_night.py`, test `tests/test_fix_bonus.py`): vá khe ignore mảnh (acdc_night, add_B0x),
   quầng đèn → lớp B2 (add_B0x), đường ray SAM 3 → ignore (m33, add_B0x). Dò ảnh mang nhãn ảnh khác bằng so chéo mask với dự đoán
   B2 của mọi ảnh + độ khớp biên mask với cạnh ảnh.
4. **Duyệt vòng 2–4**: bỏ toàn bộ ảnh AI gen add_B0x và ảnh ray m33 (lỗi vegetation không sửa nhanh được, giá trị thấp); vá vùng
   trời trống lớn ở 35 ảnh ACDC (lớp kề vùng trống, ràng buộc bởi B2; script một lần, không nằm trong repo), bỏ 2 ảnh vá hỏng;
   bỏ 4 ảnh tokyo (trần cầu vượt gán sai), 1 ảnh ACDC mất nhãn toà nhà; sửa 1 ảnh Chicago (SUV gán train → car).

Ảnh xoá theo nhóm: `ai_addB` 605, `m33_rail` 132, `mislabel_overpass` 4, `sky_fill_failed` 2, `mislabel_building` 1, `label_of_other_image` 1 — chi tiết ở `note_del.md`.

## Lưu ý

- Zip gốc **không có `data_manifest.csv`** (mục 0.4 mục 5): theo guideline là lỗi `thieu_nguon` mức nặng. Cần bổ sung nguồn /
  license cho NightCity, ACDC, IDD-AW và thông tin gen cho m33 / phu_*.
- Tên file nguồn ngoài (`nightcity_*`, `acdc_*`, `enrich_*`) không theo mẫu `add_<batch>_<nnnn>`.
- `phu_night_0237` gần trùng ảnh minival `636e1090-a63a0000` (corr 0.976): ảnh BDD train gốc của nó cùng video với ảnh minival
  này, tức rò rỉ có sẵn trong BDD. Người duyệt quyết giữ.
- `add_B03_0038` là ảnh chạng vạng (sáng hơn ngưỡng đêm), người duyệt quyết giữ.
- rider / train / motorcycle / bicycle không kiểm tự động (B2 ban đêm không đủ tin cậy cho các lớp này); chỉ có duyệt bằng mắt.
