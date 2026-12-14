# Archive — PHU

Mỗi lần chạy lại `notebooks/train_gpu_local.ipynb`, output cũ bị ghi đè. Thư mục này giữ bản notebook **đã chạy, kèm output** của từng run.

| Run | File | Nguồn |
|---|---|---|
| `segformer_b1__gpu_12g__PHU` | `segformer_b1__gpu_12g__PHU/train_gpu_local.executed.ipynb` | `git show abf4fd7:notebooks/train_gpu_local.ipynb` |
| `segformer_b1__gpu_12g__PHUW` | `segformer_b1__gpu_12g__PHUW/train_gpu_local.executed.ipynb` | notebook lưu từ VS Code sau khi chạy xong |
| `segformer_b1__gpu_12g__PHUHR` | `segformer_b1__gpu_12g__PHUHR/train_gpu_local.executed.ipynb` | queue headless nbclient |
| `segformer_b1__gpu_12g__PHUOH` | `segformer_b1__gpu_12g__PHUOH/train_gpu_local.executed.ipynb` | queue headless nbclient |
| `segformer_b1__gpu_12g__PHULONG` | `segformer_b1__gpu_12g__PHULONG/train_gpu_local.executed.ipynb` | queue headless nbclient |
| `segformer_b2__gpu_12g__PHU` | `segformer_b2__gpu_12g__PHU/train_gpu_local.executed.ipynb` | queue headless nbclient |

Quy ước: chạy xong một run thì lưu notebook, copy vào `archive/<run_name>/train_gpu_local.executed.ipynb`, rồi ghi một dòng vào bảng này.
