# Dữ liệu QC1211 của SegMAN-S Run 5

[Danh sách ảnh và mask](dataset_pairs.csv) và [manifest](dataset_manifest.json) được trích nguyên bản từ gói `m33_bdd100k_bonus_fn1_colab.zip` dùng cho [Run 5](../../progress/nam/runs/run5/plan.json). Hai file này chỉ chứa metadata. Đường dẫn trong CSV tính từ gốc gói ZIP.

| Tập | BDD100K | Bổ sung | Tổng |
|---|---:|---:|---:|
| train | 6.500 | 2.716 | 9.216 |
| minival | 500 | 217 | 717 |
| test | 1.000 | 996 | 1.996 |
| Tổng | 8.000 | 3.929 | 11.929 |

## Nhận diện đúng bản

SHA-256 của `dataset_manifest.json` là `9626bc9279f5c889092a2db63234874e465194eb59920b8f592c8fb80fb4d973`. Giá trị này phải khớp trường `manifest` trong `plan.json`. Giữ nguyên nội dung và kiểu xuống dòng của hai file trích từ ZIP.

Phần bổ sung đã đồng bộ theo Phú ngày 11/12. Cả 3.929 mask trong ZIP khớp nội dung trên nhánh `phu` tại commit `640b793`. So với tập BN1 trước QC, bản này bổ sung 1.199 cặp train và thay 152 mask test. Nếu chỉ đọc thư mục `data_bn_fn1/train` cũ, số ảnh train bổ sung sẽ là 1.517 thay vì 2.716.

## Quy ước đường dẫn

- Các tệp `../train.txt`, `../minival.txt` và `../test.txt` giữ nguyên danh sách BDD100K gốc.
- Với QC1211, lọc `dataset_pairs.csv` theo cột `split`. Cột `source` cho biết nguồn của từng cặp. Dùng `image_path` và `mask_path` trong cùng một dòng.
- Tách theo `time_group` trên 996 ảnh test bổ sung để đối chiếu [kết quả theo buổi](../../progress/nam/runs/run5/test_by_time.csv). Mỗi buổi có 332 ảnh.

## Đối chiếu với tệp trong kho

[Tra cứu 3.929 cặp bổ sung](bonus_sources.csv) theo `id`. Hai cột đường dẫn ở bảng này tính từ gốc kho Git. Dùng giá trị SHA-256 để đối chiếu nội dung với ZIP, kể cả 1.199 cặp train trong `data_bonus/toi/`. Cột `qc1211_split` dùng `val` cho phần bổ sung thuộc `minival` trong `dataset_pairs.csv`. Mỗi ID chỉ dùng một lần.
