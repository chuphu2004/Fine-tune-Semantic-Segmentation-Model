# segformer_b0__kaggle_vanh_final_bn1_dice_rare_hr_e20_b4_a2

VANH · data_final_bn1 · CE+Dice · rare_crop · cosine (head×4) · eval 720p

Đối chứng zero-shot: segformer_b0__kaggle_zeroshot. Chọn best.pt theo mIoU minival.

| Trường | Giá trị |
|---|---|
| date | 2026-12-11 |
| run_name | segformer_b0__kaggle_vanh_final_bn1_dice_rare_hr_e20_b4_a2 |
| commit | N/A |
| model | segformer_b0 |
| data_version | data_final_bn1 |
| change_vs_prev | CE+Dice · rare_crop · cosine (head×4) · eval 720p |
| total_iters | 20060 |
| train_hours | 2.9098587975660806 |
| miou_minival | 0.5231891559517402 |
| miou_test | 0.5953622026477702 |
| miou_test_tta | 0.5979851288696206 |
| map_test | 0.7572300375549251 |
| delta_vs_baseline | 0.15224215336271102 |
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
| pixel_acc_test | 0.927322031183617 |
| macc_test | 0.7060490831087026 |
| latency_ms_mean | 55.93 |
| latency_ms_p50 | 55.94 |
| latency_ms_p90 | 56.25 |
| fps | 17.88 |
| peak_mem_gb | 0.76 |

| Lớp | IoU minival | IoU test |
|---|---:|---:|
| road | 0.8898494783847847 | 0.932946081350803 |
| sidewalk | 0.5261519405966607 | 0.606496428082716 |
| building | 0.7993578578991788 | 0.8495810106853895 |
| wall | 0.36575067090074115 | 0.3392861611178194 |
| fence | 0.4496416369179856 | 0.48774755048454604 |
| pole | 0.354618533896308 | 0.49093839606422074 |
| traffic light | 0.24631989822928438 | 0.5434352478080079 |
| traffic sign | 0.4702503333617977 | 0.5021146732181859 |
| vegetation | 0.812883978223628 | 0.8636946435353784 |
| terrain | 0.42186519470288897 | 0.49232533786356997 |
| sky | 0.9362397503438605 | 0.9558118030999 |
| person | 0.5267833324441125 | 0.6352806456414042 |
| rider | 0.2923822728698803 | 0.4718376635691257 |
| car | 0.821782799941431 | 0.8755705621299126 |
| truck | 0.5034318110763326 | 0.44122898438170854 |
| bus | 0.5789825926272119 | 0.734391462656253 |
| train | 0.0773996118823705 | 0.0 |
| motorcycle | 0.4153815568998324 | 0.5045992021609631 |
| bicycle | 0.4515207118847734 | 0.5845959964577312 |

Checkpoint `/kaggle/working/m33/checkpoints/segformer_b0__kaggle_vanh_final_bn1_dice_rare_hr_e20_b4_a2/best.pt`

SHA-256 `84aef820eac52bca4cef4947d156855d3d987e0f364e3ff3047484c85774c17d`
