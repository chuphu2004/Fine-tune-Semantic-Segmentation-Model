# segformer_b0__kaggle_vanh_ce_control_e20_b4_a2

VANH · data_v0 · CE · crop thường

Đối chứng zero-shot: segformer_b0__kaggle_zeroshot. Chọn best.pt theo mIoU minival.

| Trường | Giá trị |
|---|---|
| date | 2026-12-08 |
| run_name | segformer_b0__kaggle_vanh_ce_control_e20_b4_a2 |
| commit | N/A |
| model | segformer_b0 |
| data_version | data_v0 |
| change_vs_prev | CE · crop thường |
| total_iters | 16260 |
| train_hours | 1.2648774896927801 |
| miou_minival | 0.5040610362916363 |
| miou_test | N/A |
| miou_test_tta | N/A |
| map_test | N/A |
| delta_vs_baseline | N/A |
| status | done |
| accum | 2 |
| base_short | 512 |
| batch_size | 4 |
| crop_size | [512, 512] |
| eval_batch_size | 2 |
| eval_each_epoch | True |
| eval_interval | 2500 |
| light_crop | False |
| max_iters | 20000 |
| name | segformer_b0 |
| num_workers | 2 |
| precision | fp16 |
| time_budget_hours | 6 |
| arch | segformer |
| init | cityscapes |
| hf_id | nvidia/segformer-b0-finetuned-cityscapes-1024-1024 |
| lr | 6e-05 |
| weight_decay | 0.01 |
| head_lr_mult | 10 |
| loss | ce |
| warmup_iters | 1500 |
| seed | 42 |
| pixel_acc_test | N/A |
| macc_test | N/A |

| Lớp | IoU minival | IoU test |
|---|---:|---:|
| road | 0.896683974304086 | N/A |
| sidewalk | 0.5454123778266845 | N/A |
| building | 0.7912242425735705 | N/A |
| wall | 0.4122050631596905 | N/A |
| fence | 0.4473163393519534 | N/A |
| pole | 0.27424747322461784 | N/A |
| traffic light | 0.18959037220665725 | N/A |
| traffic sign | 0.411204835342363 | N/A |
| vegetation | 0.8059744457292335 | N/A |
| terrain | 0.3965694497558824 | N/A |
| sky | 0.9293905008495893 | N/A |
| person | 0.49039531235477846 | N/A |
| rider | 0.38256673293169646 | N/A |
| car | 0.8225992426066263 | N/A |
| truck | 0.5061231400793861 | N/A |
| bus | 0.5871134718232649 | N/A |
| train | 0.0 | N/A |
| motorcycle | 0.3227894518669685 | N/A |
| bicycle | 0.36575326355403975 | N/A |

Checkpoint `/kaggle/working/m33/checkpoints/segformer_b0__kaggle_vanh_ce_control_e20_b4_a2/best.pt`

SHA-256 `d9b14e4f3ba46b9d1011bac903382ea9aaabd59f4c8cb6bcd0caa8dafd0bd8e7`
