# segformer_b0__kaggle_vanh_v7_ohem_ema720_e26_b4_a2__adapt_dice_e5

VANH · data_v0 · CE+Dice · rare_crop · cosine (head×4) · eval 720p · Stage2 Adapt

Đối chứng zero-shot: segformer_b0__kaggle_zeroshot. Chọn best.pt theo mIoU minival.

| Trường | Giá trị |
|---|---|
| date | 2026-12-12 |
| run_name | segformer_b0__kaggle_vanh_v7_ohem_ema720_e26_b4_a2__adapt_dice_e5 |
| commit | N/A |
| model | segformer_b0 |
| data_version | data_v0 |
| change_vs_prev | CE+Dice · rare_crop · cosine (head×4) · eval 720p · Stage2 Adapt |
| total_iters | 4065 |
| train_hours | 0.605899608130581 |
| miou_minival | 0.5244581344850034 |
| miou_test | 0.5981021439804524 |
| miou_test_tta | 0.6017428364820043 |
| map_test | 0.7588453449539698 |
| delta_vs_baseline | 0.1549820946953932 |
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
| pixel_acc_test | 0.927882433291674 |
| macc_test | 0.700959429059558 |
| latency_ms_mean | 58.15 |
| latency_ms_p50 | 58.22 |
| latency_ms_p90 | 58.72 |
| fps | 17.2 |
| peak_mem_gb | 0.76 |

| Lớp | IoU minival | IoU test |
|---|---:|---:|
| road | 0.8901675913714898 | 0.9304177649197751 |
| sidewalk | 0.5168530030994039 | 0.6004470977070364 |
| building | 0.8020113999348589 | 0.8532426275361578 |
| wall | 0.38410791540620187 | 0.3660971282890743 |
| fence | 0.45443648900519285 | 0.500954097219441 |
| pole | 0.35344946648186754 | 0.48747441550467413 |
| traffic light | 0.2449494427163303 | 0.5357584540355004 |
| traffic sign | 0.47139314585883774 | 0.5102881643819956 |
| vegetation | 0.816176115570328 | 0.8643701788937938 |
| terrain | 0.4198722072130023 | 0.4959024422332153 |
| sky | 0.9378314554888514 | 0.9544417258036374 |
| person | 0.5256615154079592 | 0.6249534560035594 |
| rider | 0.36133375690337716 | 0.44595612465869505 |
| car | 0.8206383005010569 | 0.8741215165494126 |
| truck | 0.5308973397432178 | 0.4646800957325581 |
| bus | 0.5667431360154087 | 0.7648216848296673 |
| train | 0.0 | 0.0007531054524834759 |
| motorcycle | 0.43589359535078787 | 0.5148747429566366 |
| bicycle | 0.4322886791468947 | 0.5743859129212812 |

Checkpoint `/kaggle/working/m33/checkpoints/segformer_b0__kaggle_vanh_v7_ohem_ema720_e26_b4_a2__adapt_dice_e5/best.pt`

SHA-256 `fc4fa84eb9c65f2b9ed64604187d07cd1d9e70518e0055d5821381da99a8487c`
