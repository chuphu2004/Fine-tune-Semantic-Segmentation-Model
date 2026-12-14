# segformer_b0__kaggle_vanh_v5_ema_rare720_e26_b4_a2

VANH · data_final_bn1 · CE+Dice · rare_crop · cosine (head×4) · eval 720p

Đối chứng zero-shot: segformer_b0__kaggle_zeroshot. Chọn best.pt theo mIoU minival.

| Trường | Giá trị |
|---|---|
| date | 2026-12-12 |
| run_name | segformer_b0__kaggle_vanh_v5_ema_rare720_e26_b4_a2 |
| commit | N/A |
| model | segformer_b0 |
| data_version | data_final_bn1 |
| change_vs_prev | CE+Dice · rare_crop · cosine (head×4) · eval 720p |
| total_iters | 26078 |
| train_hours | 3.9859180473405784 |
| miou_minival | 0.5255124538971258 |
| miou_test | 0.5975233329491134 |
| miou_test_tta | 0.599914324999301 |
| map_test | 0.7620482000031658 |
| delta_vs_baseline | 0.15440328366405426 |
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
| rare_crop_weights | {'bicycle': 5.0, 'bus': 3.0, 'fence': 5.0, 'motorcycle': 5.0, 'pole': 6.0, 'rider': 8.0, 'terrain': 6.0, 'traffic light': 4.0, 'traffic sign': 4.0, 'truck': 8.0, 'wall': 8.0} |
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
| pixel_acc_test | 0.9276590117446554 |
| macc_test | 0.7090399584280244 |
| latency_ms_mean | 56.69 |
| latency_ms_p50 | 56.76 |
| latency_ms_p90 | 57.06 |
| fps | 17.64 |
| peak_mem_gb | 0.76 |

| Lớp | IoU minival | IoU test |
|---|---:|---:|
| road | 0.8890153756153496 | 0.9324821491494811 |
| sidewalk | 0.5203937507468294 | 0.6050683550941277 |
| building | 0.8038940112412484 | 0.8518497294708859 |
| wall | 0.40803934875450776 | 0.37028574353825383 |
| fence | 0.4572767600271749 | 0.5009819896445099 |
| pole | 0.3584906420542228 | 0.4936271131363031 |
| traffic light | 0.24978770801857142 | 0.55253176789698 |
| traffic sign | 0.47831479184791664 | 0.5085630443258905 |
| vegetation | 0.8165611538227816 | 0.8626325996093007 |
| terrain | 0.4254593405535098 | 0.4929957494188484 |
| sky | 0.9367392575773213 | 0.9548646960699219 |
| person | 0.5095698183581967 | 0.6258195903154665 |
| rider | 0.3117282028931366 | 0.4368983996422471 |
| car | 0.8224171364848112 | 0.8749547990623344 |
| truck | 0.5412323733301919 | 0.4613686045112191 |
| bus | 0.5582076795402228 | 0.7472307693551792 |
| train | 0.025343483104344595 | 0.0 |
| motorcycle | 0.4224032302979671 | 0.5064035986469986 |
| bicycle | 0.4498625597770833 | 0.5743846271452051 |

Checkpoint `/kaggle/working/m33/checkpoints/segformer_b0__kaggle_vanh_v5_ema_rare720_e26_b4_a2/best.pt`

SHA-256 `b1c05fcfbbaf1959e2db0b8716f2088d404f71692379413d4aceb2e713db8b1e`
