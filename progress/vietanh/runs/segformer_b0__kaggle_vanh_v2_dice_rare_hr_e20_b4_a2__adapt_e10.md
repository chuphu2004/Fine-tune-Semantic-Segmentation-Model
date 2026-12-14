# segformer_b0__kaggle_vanh_v2_dice_rare_hr_e20_b4_a2__adapt_e10

VANH · data_v0 · CE+Dice · rare_crop · cosine (head×4) · eval 720p · Stage2 Adapt

Đối chứng zero-shot: segformer_b0__kaggle_zeroshot. Chọn best.pt theo mIoU minival.

| Trường | Giá trị |
|---|---|
| date | 2026-12-08 |
| run_name | segformer_b0__kaggle_vanh_v2_dice_rare_hr_e20_b4_a2__adapt_e10 |
| commit | N/A |
| model | segformer_b0 |
| data_version | data_v0 |
| change_vs_prev | CE+Dice · rare_crop · cosine (head×4) · eval 720p · Stage2 Adapt |
| total_iters | 8130 |
| train_hours | 1.1550315942739164 |
| miou_minival | 0.5385352519230974 |
| miou_test | 0.5924878130991089 |
| miou_test_tta | 0.597477106715649 |
| map_test | 0.7577637167487744 |
| delta_vs_baseline | 0.14936776381404976 |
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
| pixel_acc_test | 0.9245082738525735 |
| macc_test | 0.6992965655526343 |
| latency_ms_mean | 56.58 |
| latency_ms_p50 | 56.61 |
| latency_ms_p90 | 56.9 |
| fps | 17.67 |
| peak_mem_gb | 0.76 |

| Lớp | IoU minival | IoU test |
|---|---:|---:|
| road | 0.8810735959369452 | 0.920511711518769 |
| sidewalk | 0.49286519017537406 | 0.5903783189973342 |
| building | 0.7975106461604262 | 0.8475142023272282 |
| wall | 0.4207734691704102 | 0.31780647259067507 |
| fence | 0.45581708536173815 | 0.4551500168575856 |
| pole | 0.35357600552850066 | 0.48869774868436044 |
| traffic light | 0.24092742338584233 | 0.5417558829464649 |
| traffic sign | 0.4590382794863704 | 0.5012319182793098 |
| vegetation | 0.8123119543597408 | 0.8611413793924625 |
| terrain | 0.4066196559503311 | 0.48825440660411235 |
| sky | 0.9399368509046838 | 0.9498959763487814 |
| person | 0.5109313300587499 | 0.6285628994095924 |
| rider | 0.4467091955811421 | 0.4902972500141087 |
| car | 0.8180894101900024 | 0.87372231002342 |
| truck | 0.5138000642533572 | 0.4527446058307582 |
| bus | 0.6421785011261646 | 0.7686391622084805 |
| train | 0.2126465246821859 | 0.0 |
| motorcycle | 0.40142928497329694 | 0.5297314623548686 |
| bicycle | 0.42593531925358913 | 0.5512327244947566 |

Checkpoint `/kaggle/working/m33/checkpoints/segformer_b0__kaggle_vanh_v2_dice_rare_hr_e20_b4_a2__adapt_e10/best.pt`

SHA-256 `50f463fc764ae34c54c0f09791d42b00918a7b7a53a5e5e82fe02da72b59d926`
