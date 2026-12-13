# segformer_b0__kaggle_vanh_v2_al_dice_rare_hr_e20_b4_a2

VANH · data_v0 · CE+Dice · rare_crop · cosine (head×4) · eval 720p

Đối chứng zero-shot: segformer_b0__kaggle_zeroshot. Chọn best.pt theo mIoU minival.

| Trường | Giá trị |
|---|---|
| date | 2026-12-09 |
| run_name | segformer_b0__kaggle_vanh_v2_al_dice_rare_hr_e20_b4_a2 |
| commit | N/A |
| model | segformer_b0 |
| data_version | data_v2 |
| change_vs_prev | CE+Dice · rare_crop · cosine (head×4) · eval 720p |
| total_iters | 23080 |
| train_hours | 3.4205308878403002 |
| miou_minival | 0.5305736560502895 |
| miou_test | 0.5857796318108053 |
| miou_test_tta | 0.5902104652184532 |
| map_test | 0.7570737831218439 |
| delta_vs_baseline | 0.14265958252574612 |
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
| pixel_acc_test | 0.9261968417168122 |
| macc_test | 0.7071492836698031 |
| latency_ms_mean | 56.07 |
| latency_ms_p50 | 56.14 |
| latency_ms_p90 | 56.38 |
| fps | 17.83 |
| peak_mem_gb | 0.76 |

| Lớp | IoU minival | IoU test |
|---|---:|---:|
| road | 0.8869724865204663 | 0.9281465213342177 |
| sidewalk | 0.5107823802514865 | 0.5906617021353648 |
| building | 0.8027736644211829 | 0.84603782510807 |
| wall | 0.3891834634115086 | 0.3358248186285346 |
| fence | 0.4609186357569755 | 0.48024358343630125 |
| pole | 0.3599274750321389 | 0.49457072306082045 |
| traffic light | 0.2520723542760649 | 0.5518071537955987 |
| traffic sign | 0.4571113157865417 | 0.4816084969275997 |
| vegetation | 0.8135221073642616 | 0.8648721011309299 |
| terrain | 0.40667532066257706 | 0.48999783824861737 |
| sky | 0.9374888839129419 | 0.9548962675643556 |
| person | 0.5196072797721172 | 0.6242976668989472 |
| rider | 0.2784998448367135 | 0.3926049659189642 |
| car | 0.8244708044421649 | 0.8727869231879659 |
| truck | 0.5311940261059496 | 0.45144664193087314 |
| bus | 0.6316876353206019 | 0.7654805194805194 |
| train | 0.16540082193206054 | 0.0 |
| motorcycle | 0.420500403551251 | 0.49524324477145665 |
| bicycle | 0.4321105615984957 | 0.5092860108461634 |

Checkpoint `/kaggle/working/m33/checkpoints/segformer_b0__kaggle_vanh_v2_al_dice_rare_hr_e20_b4_a2/best.pt`

SHA-256 `0dd63bd8430ce7a00f51f156e4414bc24232522a1f11b289a446468cd063ddab`
