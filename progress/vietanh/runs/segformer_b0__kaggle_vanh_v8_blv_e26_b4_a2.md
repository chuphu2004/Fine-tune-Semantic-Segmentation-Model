# segformer_b0__kaggle_vanh_v8_blv_e26_b4_a2

VANH · data_final_bn1 · CE+Dice · rare_crop · cosine (head×4) · eval 720p

Đối chứng zero-shot: segformer_b0__kaggle_zeroshot. Chọn best.pt theo mIoU minival.

| Trường | Giá trị |
|---|---|
| date | 2026-12-13 |
| run_name | segformer_b0__kaggle_vanh_v8_blv_e26_b4_a2 |
| commit | 08f654bb7d80b31471c881475d38fcb7207e8f16 |
| model | segformer_b0 |
| data_version | data_final_bn1 |
| change_vs_prev | CE+Dice · rare_crop · cosine (head×4) · eval 720p |
| total_iters | 26078 |
| train_hours | 3.9065884006733333 |
| miou_minival | 0.5324650203564932 |
| miou_test | 0.5926423228478369 |
| miou_test_tta | 0.5982311641521337 |
| map_test | 0.7583917972635162 |
| delta_vs_baseline | 0.14952227356277775 |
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
| blv | {'enabled': True, 'sigma': 4} |
| seed | 42 |
| pixel_acc_test | 0.9278980600677814 |
| macc_test | 0.6906185553479065 |
| latency_ms_mean | 55.96 |
| latency_ms_p50 | 55.98 |
| latency_ms_p90 | 56.25 |
| fps | 17.87 |
| peak_mem_gb | 0.76 |

| Lớp | IoU minival | IoU test |
|---|---:|---:|
| road | 0.8882431282810227 | 0.9278217677994574 |
| sidewalk | 0.5119582293500201 | 0.5912093745861897 |
| building | 0.8045509185787828 | 0.8519058127951706 |
| wall | 0.42257577928331636 | 0.338689721439064 |
| fence | 0.45637558514660975 | 0.5042235995893608 |
| pole | 0.3499009240679717 | 0.4840604606724918 |
| traffic light | 0.24607366277155024 | 0.5449997485022288 |
| traffic sign | 0.4763774465345164 | 0.5162524719466228 |
| vegetation | 0.817238504652378 | 0.8667603928387239 |
| terrain | 0.4223228156509657 | 0.4962147199397595 |
| sky | 0.9367509764858932 | 0.9553745990702869 |
| person | 0.5205292962580178 | 0.6257134305846537 |
| rider | 0.37710025157396665 | 0.38804325040741666 |
| car | 0.8222382492318911 | 0.8739000347178522 |
| truck | 0.5274448922984512 | 0.47142179506746795 |
| bus | 0.5928356598926766 | 0.7391134488243575 |
| train | 0.054080446407812136 | 0.0 |
| motorcycle | 0.42896874448172345 | 0.5177955319173324 |
| bicycle | 0.4612698758258045 | 0.5667039734104662 |

Checkpoint `/kaggle/working/m33/checkpoints/segformer_b0__kaggle_vanh_v8_blv_e26_b4_a2/best.pt`

SHA-256 `fbe69abff9c8723c82d18c13765b126b4fed0c805197b79ae81ff5e6bbca384f`
