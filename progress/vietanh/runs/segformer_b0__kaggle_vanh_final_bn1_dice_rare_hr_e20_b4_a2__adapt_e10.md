# segformer_b0__kaggle_vanh_final_bn1_dice_rare_hr_e20_b4_a2__adapt_e10

VANH · data_v0 · CE+Dice · rare_crop · cosine (head×4) · eval 720p · Stage2 Adapt

Đối chứng zero-shot: segformer_b0__kaggle_zeroshot. Chọn best.pt theo mIoU minival.

| Trường | Giá trị |
|---|---|
| date | 2026-12-11 |
| run_name | segformer_b0__kaggle_vanh_final_bn1_dice_rare_hr_e20_b4_a2__adapt_e10 |
| commit | N/A |
| model | segformer_b0 |
| data_version | data_v0 |
| change_vs_prev | CE+Dice · rare_crop · cosine (head×4) · eval 720p · Stage2 Adapt |
| total_iters | 8130 |
| train_hours | 1.1453551940450102 |
| miou_minival | 0.5250675755047405 |
| miou_test | 0.5979918265206369 |
| miou_test_tta | 0.6010774108095964 |
| map_test | 0.7609639727277354 |
| delta_vs_baseline | 0.1548717772355777 |
| status | done |
| accum | 2 |
| base_short | 640 |
| batch_size | 4 |
| crop_size | [640, 640] |
| eval_batch_size | 2 |
| eval_each_epoch | True |
| eval_interval | 2500 |
| eval_short | 720 |
| max_iters | 25000 |
| name | segformer_b0 |
| num_workers | 2 |
| precision | fp16 |
| rare_crop | True |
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
| seed | 42 |
| pixel_acc_test | 0.9270482603223469 |
| macc_test | 0.7029758127013492 |
| latency_ms_mean | 56.31 |
| latency_ms_p50 | 56.33 |
| latency_ms_p90 | 56.59 |
| fps | 17.76 |
| peak_mem_gb | 0.76 |

| Lớp | IoU minival | IoU test |
|---|---:|---:|
| road | 0.88844138048931 | 0.9275912782035086 |
| sidewalk | 0.5147076057462024 | 0.5989455589402068 |
| building | 0.8000227637711936 | 0.8516700978559716 |
| wall | 0.3718069817986295 | 0.35301445998123604 |
| fence | 0.4470840145443071 | 0.49246518362873426 |
| pole | 0.3593419136894142 | 0.49099824414889803 |
| traffic light | 0.24407540868764124 | 0.5387145862991148 |
| traffic sign | 0.4695528314458316 | 0.5176696876193811 |
| vegetation | 0.8143436231600916 | 0.8651681489998768 |
| terrain | 0.41491329281604095 | 0.488272082952545 |
| sky | 0.9361241024237955 | 0.9549193024208014 |
| person | 0.5348579722361317 | 0.6395596445649436 |
| rider | 0.3316066715582666 | 0.484520035064435 |
| car | 0.8213110405972505 | 0.8732781059665918 |
| truck | 0.5310454086944663 | 0.4574901528537891 |
| bus | 0.5507766430985616 | 0.7298009970870736 |
| train | 0.12550025654181632 | 0.0 |
| motorcycle | 0.3810118584044789 | 0.5197176268513617 |
| bicycle | 0.43976016488664044 | 0.5780495104536321 |

Checkpoint `/kaggle/working/m33/checkpoints/segformer_b0__kaggle_vanh_final_bn1_dice_rare_hr_e20_b4_a2__adapt_e10/best.pt`

SHA-256 `b7bfdec52561a4a181dba2221e550bb5930381e2d76c45ff528a38b9098a89ff`
