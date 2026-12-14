# segformer_b0__kaggle_vanh_v8_blv_e26_b4_a2__adapt_blv_e5

VANH · data_v0 · CE+Dice · rare_crop · cosine (head×4) · eval 720p · Stage2 Adapt

Đối chứng zero-shot: segformer_b0__kaggle_zeroshot. Chọn best.pt theo mIoU minival.

| Trường | Giá trị |
|---|---|
| date | 2026-12-13 |
| run_name | segformer_b0__kaggle_vanh_v8_blv_e26_b4_a2__adapt_blv_e5 |
| commit | 08f654bb7d80b31471c881475d38fcb7207e8f16 |
| model | segformer_b0 |
| data_version | data_v0 |
| change_vs_prev | CE+Dice · rare_crop · cosine (head×4) · eval 720p · Stage2 Adapt |
| total_iters | 4065 |
| train_hours | 0.5995152091911228 |
| miou_minival | 0.5323074714611141 |
| miou_test | 0.5965716388237865 |
| miou_test_tta | 0.6020488627683075 |
| map_test | 0.7595082266115304 |
| delta_vs_baseline | 0.15345158953872734 |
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
| blv | {'enabled': True, 'sigma': 4} |
| seed | 42 |
| pixel_acc_test | 0.9280377998705341 |
| macc_test | 0.6940300827673416 |
| latency_ms_mean | 56.33 |
| latency_ms_p50 | 56.4 |
| latency_ms_p90 | 56.64 |
| fps | 17.75 |
| peak_mem_gb | 0.76 |

| Lớp | IoU minival | IoU test |
|---|---:|---:|
| road | 0.8895674806422571 | 0.927281166338859 |
| sidewalk | 0.514016944211873 | 0.593079406679039 |
| building | 0.8038260440611733 | 0.8537852871729905 |
| wall | 0.4036420905619636 | 0.36271177780596786 |
| fence | 0.4596081715788889 | 0.5057625540471603 |
| pole | 0.3507321039182297 | 0.48600290032107346 |
| traffic light | 0.24383577415865715 | 0.5403610362384973 |
| traffic sign | 0.47434520641443 | 0.525163380371446 |
| vegetation | 0.8166608332118833 | 0.8656469285126456 |
| terrain | 0.418635575333182 | 0.4936480132466227 |
| sky | 0.9387192273744326 | 0.9541476528893235 |
| person | 0.5208319293928516 | 0.6235126873464267 |
| rider | 0.4153682668696239 | 0.3929594902899115 |
| car | 0.8220437496167331 | 0.8748686131452642 |
| truck | 0.5249810067043965 | 0.47805527339926435 |
| bus | 0.6142008438428317 | 0.7571952415808629 |
| train | 0.025834726947696212 | 0.0 |
| motorcycle | 0.4268810458279228 | 0.5247760433947269 |
| bicycle | 0.45011093709214306 | 0.5759036848718623 |

Checkpoint `/kaggle/working/m33/checkpoints/segformer_b0__kaggle_vanh_v8_blv_e26_b4_a2__adapt_blv_e5/best.pt`

SHA-256 `36db9b212e2fc86d76774ff6689b705f2697f88b397bbb287b62d1e9952f486d`
