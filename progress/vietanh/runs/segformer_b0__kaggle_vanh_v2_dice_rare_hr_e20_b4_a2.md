# segformer_b0__kaggle_vanh_v2_dice_rare_hr_e20_b4_a2

VANH · data_v1 · CE+Dice · rare_crop · cosine (head×4) · eval 720p

Đối chứng zero-shot: segformer_b0__kaggle_zeroshot. Chọn best.pt theo mIoU minival.

| Trường | Giá trị |
|---|---|
| date | 2026-12-08 |
| run_name | segformer_b0__kaggle_vanh_v2_dice_rare_hr_e20_b4_a2 |
| commit | N/A |
| model | segformer_b0 |
| data_version | data_v1 |
| change_vs_prev | CE+Dice · rare_crop · cosine (head×4) · eval 720p |
| total_iters | 22260 |
| train_hours | 3.243770743915829 |
| miou_minival | 0.5437438935875899 |
| miou_test | 0.5925081577655074 |
| miou_test_tta | 0.5981027133670094 |
| map_test | 0.7554401172738943 |
| delta_vs_baseline | 0.1493881084804482 |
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
| lr | 6e-05 |
| weight_decay | 0.01 |
| head_lr_mult | 4 |
| loss | ce_dice |
| dice_weight | 0.25 |
| lr_schedule | cosine |
| min_lr_ratio | 0.05 |
| warmup_iters | 1000 |
| seed | 42 |
| pixel_acc_test | 0.9262050189713248 |
| macc_test | 0.7033378131761361 |
| latency_ms_mean | 56.12 |
| latency_ms_p50 | 56.14 |
| latency_ms_p90 | 56.49 |
| fps | 17.82 |
| peak_mem_gb | 0.76 |

| Lớp | IoU minival | IoU test |
|---|---:|---:|
| road | 0.8840737354721039 | 0.9281964124915344 |
| sidewalk | 0.5013158702834817 | 0.597733174950246 |
| building | 0.8006558377622143 | 0.8486594435285195 |
| wall | 0.43113187313080137 | 0.3276532674094393 |
| fence | 0.46673198929383297 | 0.46964265456950016 |
| pole | 0.3513285425795489 | 0.4865133500496422 |
| traffic light | 0.24227150351106053 | 0.545409730880182 |
| traffic sign | 0.45344544411394233 | 0.47990707324797 |
| vegetation | 0.8114656085070493 | 0.8629049611875633 |
| terrain | 0.4081424275817898 | 0.493511799636487 |
| sky | 0.9349102848732394 | 0.9545205174649146 |
| person | 0.5193650875232976 | 0.63237440408046 |
| rider | 0.3650491059578678 | 0.4878964130321018 |
| car | 0.8206528108358464 | 0.8714378684545012 |
| truck | 0.5174171553577935 | 0.4498156339771586 |
| bus | 0.6593492944876576 | 0.7556593528559059 |
| train | 0.2994858611825193 | 0.0 |
| motorcycle | 0.4181436567164179 | 0.49724007535252235 |
| bicycle | 0.44619788899374313 | 0.5685788643759915 |

Checkpoint `/kaggle/working/m33/checkpoints/segformer_b0__kaggle_vanh_v2_dice_rare_hr_e20_b4_a2/best.pt`

SHA-256 `128ee203546769cd2146b5bec3f2de1def3f8d33ab9393ad1341dc31f867cefb`
