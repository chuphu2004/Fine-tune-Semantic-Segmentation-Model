# segformer_b0__kaggle_vanh_v6_ema_bal720_e26_b4_a2__adapt_dice_e5

VANH · data_v0 · CE+Dice · rare_crop · cosine (head×4) · eval 720p · Stage2 Adapt

Đối chứng zero-shot: segformer_b0__kaggle_zeroshot. Chọn best.pt theo mIoU minival.

| Trường | Giá trị |
|---|---|
| date | 2026-12-12 |
| run_name | segformer_b0__kaggle_vanh_v6_ema_bal720_e26_b4_a2__adapt_dice_e5 |
| commit | N/A |
| model | segformer_b0 |
| data_version | data_v0 |
| change_vs_prev | CE+Dice · rare_crop · cosine (head×4) · eval 720p · Stage2 Adapt |
| total_iters | 4065 |
| train_hours | 0.5914270631066595 |
| miou_minival | 0.5282828116757159 |
| miou_test | 0.6010820308398941 |
| miou_test_tta | 0.6038850105660847 |
| map_test | 0.7611658933373886 |
| delta_vs_baseline | 0.15796198155483493 |
| status | done |
| accum | 2 |
| base_short | 720 |
| batch_size | 4 |
| crop_size | [640, 640] |
| eval_batch_size | 2 |
| eval_each_epoch | True |
| eval_interval | 2500 |
| eval_short | 720 |
| max_iters | 35000 |
| name | segformer_b0 |
| num_workers | 2 |
| precision | fp16 |
| rare_crop | True |
| rare_crop_weights | {'bicycle': 8.0, 'bus': 3.0, 'fence': 5.0, 'motorcycle': 8.0, 'person': 4.0, 'pole': 6.0, 'rider': 8.0, 'terrain': 6.0, 'traffic light': 5.0, 'traffic sign': 4.0, 'truck': 8.0, 'wall': 8.0} |
| time_budget_hours | 6 |
| arch | segformer |
| init | cityscapes |
| hf_id | nvidia/segformer-b0-finetuned-cityscapes-1024-1024 |
| lr | 1.5e-05 |
| weight_decay | 0.01 |
| head_lr_mult | 4 |
| loss | ce_dice |
| dice_weight | 0.25 |
| lr_schedule | cosine |
| min_lr_ratio | 0.1 |
| warmup_iters | 200 |
| ema_decay | 0.999 |
| seed | 42 |
| pixel_acc_test | 0.928236909607833 |
| macc_test | 0.7078700976218754 |
| latency_ms_mean | 56.74 |
| latency_ms_p50 | 56.84 |
| latency_ms_p90 | 57.07 |
| fps | 17.63 |
| peak_mem_gb | 0.76 |

| Lớp | IoU minival | IoU test |
|---|---:|---:|
| road | 0.8901348604627614 | 0.9320384940003874 |
| sidewalk | 0.5247451392786842 | 0.6052079898727749 |
| building | 0.8033066971877962 | 0.8525703902718385 |
| wall | 0.3897543762025495 | 0.33891632895884016 |
| fence | 0.4570247609969617 | 0.4925084197513519 |
| pole | 0.3581160685709924 | 0.49463130333731586 |
| traffic light | 0.2492493157970549 | 0.5496592269215678 |
| traffic sign | 0.4755400324690689 | 0.5211823345580064 |
| vegetation | 0.816041482993633 | 0.8637728516570697 |
| terrain | 0.4267506051609245 | 0.4948287018923436 |
| sky | 0.9375025675836813 | 0.955780632180111 |
| person | 0.5146661645631064 | 0.630027616918728 |
| rider | 0.37844248583056606 | 0.46171835282155566 |
| car | 0.8225752058599791 | 0.8765972976823637 |
| truck | 0.544056076898819 | 0.477545000786653 |
| bus | 0.5705314746493384 | 0.7659112040612683 |
| train | 0.0 | 0.0 |
| motorcycle | 0.4370504893270492 | 0.526558941234795 |
| bicycle | 0.44188561800563597 | 0.5811034990510157 |

Checkpoint `/kaggle/working/m33/checkpoints/segformer_b0__kaggle_vanh_v6_ema_bal720_e26_b4_a2__adapt_dice_e5/best.pt`

SHA-256 `68707ace0b6122549cf183340e94e035331fa749f31f575ef0a50b88d34bfa29`
