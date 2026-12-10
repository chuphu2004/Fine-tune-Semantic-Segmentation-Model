# Báo cáo QC `data_bonus/sang/` (Nguyễn Việt Anh · QC Sáng)

- **Nguồn kiểm tra**: Thư mục `data_bonus/sang/` (913 cặp ảnh + mask `_train_id.png`, đối chiếu từ nhánh `LuuNam` commit `a0be81d` và Google Drive `data_bonus`).
- **Kết quả xử lý trên Google Drive**: Đã giữ nguyên **844 ảnh đạt chuẩn** và chuyển vào Thùng rác **69 cặp `bdd_uuid`** bị lỗi (`69 .jpg` trong `sang/images/` + `69 _train_id.png` trong `sang/label/`).

## 1. Tổng hợp phân loại

| Tập con | Số lượng | Trạng thái QC | Ghi chú kiểm tra |
|---|---:|---|---|
| `mapillary_*` | 583 | **Đạt chuẩn (giữ nguyên)** | Soi mẫu 10 ảnh: `0/10` lỗi `person`/`rider`, biên sắc nét, vùng xe chủ thể được gán `255` (`ignore`). |
| `acdc_*` | 209 | **Đạt chuẩn (giữ nguyên)** | Soi mẫu 10 ảnh: tách `rider` / `bicycle` / `person` chuẩn, nắp capo gán `255` (`ignore`). |
| `enrich_*` (`iddaw`) | 52 | **Đạt chuẩn (giữ nguyên)** | Soi mẫu 10 ảnh: `rider` / `motorcycle` / `person` chi tiết, không dính nắp capo. |
| `bdd_uuid` (`<8-hex>-<8-hex>`) | 69 | **Đã xóa trên Google Drive** | Thuộc bộ 150 ảnh pre-label AL+SAM (`69` ở `sang/` + `81` ở `chieu/`). **53/69 ảnh** tô nhầm `road` lên nắp capo/táp-lô; **18/69 ảnh** có `person` chạm sát xe 2 bánh (4 ảnh `rider = 0`). |

## 2. Danh sách 69 ID `bdd_uuid` đã xóa khỏi `data_bonus/sang/`

Mỗi ID tương ứng 2 file đã xóa: `sang/images/<stem>.jpg` và `sang/label/<stem>_train_id.png`:

```text
002d290d-89f4e5c0
02f95a54-6494531c
04c49cc4-f994251e
04ce1444-dfa45792
08c272df-0638c5ca
0bf2ff3e-6ee7f304
0ed0d326-5ec5573f
1125356f-edb7f7c8
116dea8e-8ed037dd
14968e59-32fa4a40
152b261b-776bfbb0
186ca5af-9c1c6524
1be335cc-3074a07c
20bbb832-0267ea80
221fa2a1-4b37bd43
258f40af-d9c871aa
27642d00-53875a7e
2954b457-c58e8b45
29c456f0-ac600eb6
2a930317-df39a668
2c085480-9eb8df46
2d447c6d-b611fde7
3036fc91-0ee6a8c4
3a2c9062-0cb2922f
3a381a06-7edeba01
3a6ae2aa-397c6af6
3d023342-126013c7
3e7ed6ad-87ee042e
3ebef51a-f2c85c45
410fcb09-c5226e17
42390ffb-b1fd9009
4deaffd1-c6feea35
4e39f281-319afdfd
4eea0d79-04541783
4f21b6b4-a1827004
53279429-2c27c968
55c6dbef-00cb78ef
5b882b40-f32c52a5
5d7a546f-762c55d4
5f79678a-5b16b99d
617336b2-722db399
62a707ab-f6043cb4
6ced85c7-9b50a3e5
6fe61342-71024279
71c52c0f-774abd3c
72fdde58-64cbde72
73e5ce7c-8a5e277a
7f041bf7-7c01eeaf
8888d767-49dbc4e5
8a761798-2250e90e
8ab15e87-0bed87cd
8d1398c8-bd5dd2f1
8edff929-24b4cefe
8ee48b61-9be0aba8
93608d44-9444aa3f
989bd529-779a95b6
99131a21-9da9c26b
99b14c2c-774a0142
9e7ff3bb-f0920d6a
9f1de09d-7d130f33
a0b354a1-6d762ec2
a1e747b1-9f22bc39
a37ed628-303a9552
a4f2b992-29aa8efd
a4f2b992-9de3eb58
a9141279-874ecade
ae57703a-67ec037a
af524ac0-a2274ad0
b05160eb-73c0e8bb
```
