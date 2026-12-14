# segformer_b0__kaggle_vanh_v2_al_dice_rare_hr_e20_b4_a2__adapt_e10

VANH · data_v0 · CE+Dice · rare_crop · cosine (head×4) · eval 720p · Stage2 Adapt

Đối chứng zero-shot: segformer_b0__kaggle_zeroshot. Chọn best.pt theo mIoU minival.

| Trường | Giá trị |
|---|---|
| date | 2026-12-09 |
| run_name | segformer_b0__kaggle_vanh_v2_al_dice_rare_hr_e20_b4_a2__adapt_e10 |
| commit | N/A |
| model | segformer_b0 |
| data_version | data_v0 |
| change_vs_prev | CE+Dice · rare_crop · cosine (head×4) · eval 720p · Stage2 Adapt |
| total_iters | 8130 |
| train_hours | 1.1680743140691785 |
| miou_minival | 0.5362278543395298 |
| miou_test | 0.5952580134004772 |
| miou_test_tta | 0.6009507845020712 |
| map_test | 0.7636181237653149 |
| delta_vs_baseline | 0.15213796411541808 |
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
| pixel_acc_test | 0.9265951893930637 |
| macc_test | 0.708054824755694 |
| latency_ms_mean | 56.55 |
| latency_ms_p50 | 56.63 |
| latency_ms_p90 | 56.96 |
| fps | 17.69 |
| peak_mem_gb | 0.76 |

| Lớp | IoU minival | IoU test |
|---|---:|---:|
| road | 0.8887915671542366 | 0.9281115285558899 |
| sidewalk | 0.5098737358425026 | 0.5940609978092983 |
| building | 0.8026942110823028 | 0.8485958225669994 |
| wall | 0.4241098820052124 | 0.3449676214634328 |
| fence | 0.4722462270465107 | 0.4828076062696832 |
| pole | 0.36333814166216566 | 0.4989632652563608 |
| traffic light | 0.2520765105503873 | 0.5523487231376395 |
| traffic sign | 0.4672175523168586 | 0.5176306865765243 |
| vegetation | 0.8150748551914201 | 0.8644060507117235 |
| terrain | 0.4111367660062869 | 0.49336345049540214 |
| sky | 0.9395944820863152 | 0.9536733622038781 |
| person | 0.5200975632031998 | 0.6370314057809943 |
| rider | 0.32122859193928827 | 0.4861368125990646 |
| car | 0.8261362996413575 | 0.8744038769763001 |
| truck | 0.537328214322282 | 0.4588811830007098 |
| bus | 0.6644532951470642 | 0.7604248248646731 |
| train | 0.08461348886880801 | 0.0 |
| motorcycle | 0.44060220132416816 | 0.5060592847638308 |
| bicycle | 0.4477156470606983 | 0.5080357515766613 |

Checkpoint `/kaggle/working/m33/checkpoints/segformer_b0__kaggle_vanh_v2_al_dice_rare_hr_e20_b4_a2__adapt_e10/best.pt`

SHA-256 `abf1cf57d4e47c8419f779562a9dfc5795bd7a256f17f5d38d6501cc5b93fe12`
