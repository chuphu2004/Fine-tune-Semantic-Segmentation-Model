# segformer_b0__kaggle_vanh_v1_ce_control_e20_b4_a2__adapt_e4

VANH · data_v0 · CE · crop thường

Đối chứng zero-shot: segformer_b0__kaggle_zeroshot. Chọn best.pt theo mIoU minival.

| Trường | Giá trị |
|---|---|
| date | 2026-12-08 |
| run_name | segformer_b0__kaggle_vanh_v1_ce_control_e20_b4_a2__adapt_e4 |
| commit | N/A |
| model | segformer_b0 |
| data_version | data_v0 |
| change_vs_prev | CE · crop thường |
| total_iters | 3252 |
| train_hours | 0.22908227811360524 |
| miou_minival | 0.511279496016983 |
| miou_test | 0.579555871065013 |
| miou_test_tta | 0.5917387320209438 |
| map_test | 0.7463358145123467 |
| delta_vs_baseline | 0.1364358217799539 |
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
| lr | 1.5e-05 |
| weight_decay | 0.01 |
| head_lr_mult | 10 |
| loss | ce |
| warmup_iters | 200 |
| seed | 42 |
| pixel_acc_test | 0.9248120200201563 |
| macc_test | 0.6693634858535958 |
| latency_ms_mean | 20.48 |
| latency_ms_p50 | 20.52 |
| latency_ms_p90 | 20.76 |
| fps | 48.82 |
| peak_mem_gb | 0.4 |

| Lớp | IoU minival | IoU test |
|---|---:|---:|
| road | 0.8959396099484331 | 0.9359338469265054 |
| sidewalk | 0.5411063396591931 | 0.6173390566020147 |
| building | 0.7968151176927268 | 0.8393175965045613 |
| wall | 0.41723915224192343 | 0.3711864725323997 |
| fence | 0.4436235602183366 | 0.48333196161781083 |
| pole | 0.28582052152801446 | 0.3948526947881334 |
| traffic light | 0.1917968635402032 | 0.44342875981144514 |
| traffic sign | 0.4088467917152341 | 0.41822161534836155 |
| vegetation | 0.806496886797912 | 0.8533801551447865 |
| terrain | 0.4165838138154768 | 0.46785592845650004 |
| sky | 0.9312565729472512 | 0.9514463121543759 |
| person | 0.4954139373741759 | 0.5937727501431372 |
| rider | 0.3850151649184886 | 0.4912190176162801 |
| car | 0.8319229450350814 | 0.8743176891499183 |
| truck | 0.5519118684258365 | 0.48440401971064945 |
| bus | 0.5616920367736734 | 0.7505926719815806 |
| train | 0.0 | 0.0 |
| motorcycle | 0.34875611047109006 | 0.5041655399273207 |
| bicycle | 0.40407313121962507 | 0.536795461819466 |

Checkpoint `/kaggle/working/m33/checkpoints/segformer_b0__kaggle_vanh_v1_ce_control_e20_b4_a2__adapt_e4/best.pt`

SHA-256 `0224edd30af299bc8fa44c3590e715d6ba8fa19050c7941ed735ceeeab9c0c86`
