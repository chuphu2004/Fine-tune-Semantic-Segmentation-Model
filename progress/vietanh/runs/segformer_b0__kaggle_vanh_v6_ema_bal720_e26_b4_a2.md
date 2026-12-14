# segformer_b0__kaggle_vanh_v6_ema_bal720_e26_b4_a2

VANH · data_final_bn1 · CE+Dice · rare_crop · cosine (head×4) · eval 720p

Đối chứng zero-shot: segformer_b0__kaggle_zeroshot. Chọn best.pt theo mIoU minival.

| Trường | Giá trị |
|---|---|
| date | 2026-12-12 |
| run_name | segformer_b0__kaggle_vanh_v6_ema_bal720_e26_b4_a2 |
| commit | N/A |
| model | segformer_b0 |
| data_version | data_final_bn1 |
| change_vs_prev | CE+Dice · rare_crop · cosine (head×4) · eval 720p |
| total_iters | 26078 |
| train_hours | 3.8586669907577336 |
| miou_minival | 0.5248474577520051 |
| miou_test | 0.5978014274824518 |
| miou_test_tta | 0.6005972930703466 |
| map_test | 0.7606320973615355 |
| delta_vs_baseline | 0.15468137819739264 |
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
| lr | 6e-05 |
| weight_decay | 0.01 |
| head_lr_mult | 4 |
| loss | ce_dice |
| dice_weight | 0.25 |
| lr_schedule | cosine |
| min_lr_ratio | 0.05 |
| warmup_iters | 1000 |
| ema_decay | 0.999 |
| seed | 42 |
| pixel_acc_test | 0.9276718671026564 |
| macc_test | 0.7077640116614993 |
| latency_ms_mean | 56.33 |
| latency_ms_p50 | 56.35 |
| latency_ms_p90 | 56.67 |
| fps | 17.75 |
| peak_mem_gb | 0.76 |

| Lớp | IoU minival | IoU test |
|---|---:|---:|
| road | 0.8895664186326044 | 0.9318773025589971 |
| sidewalk | 0.5214638209077883 | 0.5982653234555746 |
| building | 0.803517615862954 | 0.8513486209641508 |
| wall | 0.3862057579157953 | 0.3522146770008239 |
| fence | 0.4542128136101387 | 0.4926564548483619 |
| pole | 0.35832900827747083 | 0.4936351550356825 |
| traffic light | 0.24963934359357337 | 0.5493739009028292 |
| traffic sign | 0.4750693341383523 | 0.5039639779452026 |
| vegetation | 0.8161786305309437 | 0.8637489982873396 |
| terrain | 0.42398712901203806 | 0.49074015613230765 |
| sky | 0.9359793918347955 | 0.9558411700505102 |
| person | 0.5378036171514256 | 0.6305297644196203 |
| rider | 0.2945770021361493 | 0.4438692118807064 |
| car | 0.8232879736285575 | 0.8749155502443233 |
| truck | 0.5334063419343399 | 0.47332296468740925 |
| bus | 0.5726999986182374 | 0.7467204868899416 |
| train | 0.007270083605961469 | 0.0 |
| motorcycle | 0.42386694386694385 | 0.5171698234717462 |
| bicycle | 0.46504047203002685 | 0.5880335833910578 |

Checkpoint `/kaggle/working/m33/checkpoints/segformer_b0__kaggle_vanh_v6_ema_bal720_e26_b4_a2/best.pt`

SHA-256 `124abe81042bf38e6ec4391d815c350a0da4c444787c8ae65bff6bea644cce09`
