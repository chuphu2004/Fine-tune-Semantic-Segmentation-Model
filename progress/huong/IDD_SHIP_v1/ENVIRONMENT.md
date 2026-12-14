# ENVIRONMENT — Môi trường sinh IDD_B001 / IDD_B002 và mức độ tái lập

> Audit ngày 2026-12-10. Tài liệu này chỉ ghi lại những gì có bằng chứng. Chỗ nào chưa kiểm chứng thì ghi rõ **NOT TESTED** / **INFERRED**.

## 1. Môi trường

| Thành phần | Giá trị | Mức chắc chắn |
|---|---|---|
| OS / CPU | macOS 14.8.7, arm64 (Apple Silicon) | Quan sát trực tiếp trên máy sinh batch (audit 2026-12-10) |
| Python | CPython 3.12.4 (pyenv), venv `Projects/.venv` cùng cấp workspace với `data_profiler/` | INFERRED — xem §2 |
| numpy | 2.5.5 | INFERRED — xem §2 |
| Pillow | 13.0.0 | INFERRED — xem §2 |
| PyYAML | 6.0.4 (có libyaml C binding) | INFERRED — xem §2 |
| matplotlib | 3.11.2 (chỉ cho chart) | Khớp metadata `Software` trong 9 PNG chart |
| profiler | `0.1.0` (`profiler/__init__.py`) | Code đi kèm gói |
| IDD archive | `idd-segmentation.tar.gz`, SHA-256 `49c0085eadd86d53d5b7ae0bfa98e3584d49a725aa58a2895e7c594a07b40802` | Ghi trong `batch_config.yaml` (cả 2 batch) |
| Mapping | `idd_to_bdd100k19_v2.yaml`, SHA-256 `4ef4dab1…a7` | Ghi trong `batch_config.yaml` |
| Source config | `idd_segmentation.yaml`, SHA-256 `7e31f033…dafd6` | Ghi trong `batch_config.yaml` |

Bản lock: `requirements-lock.txt` chỉ gồm closure runtime của numpy, Pillow, PyYAML và matplotlib. Venv gốc còn nhiều package không liên quan (torch, pandas…); những package đó không được đưa vào lock.

## 2. Bằng chứng về phiên bản (vì sao ghi INFERRED)

`batch_config.yaml`, `batch_summary.json` và `logs/IDD_B002_execute.log` **không ghi** interpreter hay phiên bản thư viện. Vì vậy phiên bản ở trên được suy ra từ các bằng chứng sau, không phải từ một bản ghi trực tiếp:

- **E1 — Tài liệu gốc:** README, REPRODUCE.md, HANDOFF.md và WORK_LOG của `data_profiler` đều chỉ định `../Projects/.venv/bin/python` là interpreter đã dùng và đã verify. Các tài liệu này cũng ghi rằng `python3` của hệ thống không có PyYAML.
- **E2 — Không có lựa chọn khác về phiên bản:** Audit đã kiểm tra mọi interpreter tìm thấy trên máy. Tất cả các interpreter có đủ numpy + Pillow + PyYAML (đủ để chạy `harmonize`) đều có đúng numpy 2.5.5, Pillow 13.0.0, PyYAML 6.0.4. Vậy dù lệnh chạy bằng venv nào trong số đó, phiên bản ba thư viện này vẫn như nhau.
- **E3 — Môi trường không đổi:** Trong `Projects/.venv`, dist-info mới nhất có mtime 2026-11-30 21:48. Không có dist-info nào bị sửa sau 2026-12-09 20:00. Thời điểm này trước khi sinh IDD_B001 (2026-12-09 20:05–20:10) và IDD_B002 (2026-12-10 17:33–17:41).
- **E4 — Chart:** 9 PNG có metadata `Matplotlib version3.11.2`.

Giới hạn: mtime không phải bằng chứng mật mã và có thể bị thay đổi. Phiên bản numpy/Pillow lúc chạy chưa bao giờ được ghi vào output.

## 3. Ba mức tái lập

| Mức | Ý nghĩa | IDD_B001 | IDD_B002 |
|---|---|---|---|
| **A. Metadata consistency** | Metadata trong gói giống hệt output gốc và gói còn nguyên vẹn | **VERIFIED**: `manifest.csv`, `validation_report.csv`, `class_mapping.yaml` byte-identical với `data_profiler/outputs/batches/` (audit 2026-12-10); `SHA256SUMS.txt` OK | **VERIFIED** (như B001) |
| **B. Same-machine reproducibility** | Chạy lại `harmonize` trên cùng máy, cùng môi trường, cho ra hash giống hệt | **VERIFIED theo log**: WORK_LOG MINING-005 (2026-12-09) ghi re-execution vào `/tmp`, `manifest.csv` và `validation_report.csv` byte-identical, pixel fingerprint `aef31cd9…1c01` khớp. Lần audit này không chạy lại. | **NOT TESTED**: mới chạy 1 lần. `validate-batch` 0 invalid chỉ chứng minh file khớp manifest của chính nó, không chứng minh tái lập. |
| **C. Cross-machine reproducibility** | Máy khác hoặc người khác, tự tải archive, dựng lại và `verify_reproduction.py` trả exit 0 | **NOT TESTED** | **NOT TESTED** |

Chưa được phép tuyên bố gói này tái lập được trên máy khác cho đến khi mức C có bằng chứng thật: máy, OS, phiên bản, lệnh đã chạy và output của `verify_reproduction.py`.

### Diễn giải khi so sánh bị lệch

- `source_image_sha256` / `annotation_sha256` là hash của file lấy từ archive. Nếu hai cột này lệch thì gần như chắc chắn archive khác bản gốc. Nên kiểm tra `archive_sha256` trước.
- Nếu chỉ `native_mask_sha256` / `image_sha256` / `mask_sha256` lệch thì nguyên nhân nằm ở môi trường xử lý: rasterize/resize (Pillow, numpy) hoặc PNG encoder/zlib. Hash ở đây là hash của byte file PNG, nên có thể lệch dù pixel giống nhau. So sánh pixel-level nằm ngoài phạm vi của gói này.

## 4. Lệnh tái tạo môi trường và kiểm tra

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements-lock.txt
.venv/bin/python -m unittest discover -s tests
# sau khi dựng lại batch vào outputs/rebuilt (README §2):
.venv/bin/python -m profiler validate-batch --batch-dir outputs/rebuilt/IDD_B001
.venv/bin/python verify_reproduction.py --expected outputs/batches/IDD_B001/manifest.csv --actual outputs/rebuilt/IDD_B001/manifest.csv
```

Wheel trên Linux/x86 có thể là bản build khác dù cùng số phiên bản. Đây chính là thứ mức C cần kiểm chứng.
