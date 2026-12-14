# segformer_b0__kaggle_vanh_v7_ohem_ema720_e26_b4_a2

VANH · data_final_bn1 · ohem_ce_dice · rare_crop · cosine (head×4) · eval 720p

Đối chứng zero-shot: segformer_b0__kaggle_zeroshot. Chọn best.pt theo mIoU minival.

| Trường | Giá trị |
|---|---|
| date | 2026-12-12 |
| run_name | segformer_b0__kaggle_vanh_v7_ohem_ema720_e26_b4_a2 |
| commit | N/A |
| model | segformer_b0 |
| data_version | data_final_bn1 |
| change_vs_prev | ohem_ce_dice · rare_crop · cosine (head×4) · eval 720p |
| total_iters | 26078 |
| train_hours | 4.060380508259954 |
| miou_minival | 0.523424096117582 |
| miou_test | 0.5958649985448625 |
| miou_test_tta | 0.5986092825773407 |
| map_test | 0.7546451543813621 |
| delta_vs_baseline | 0.15274494925980336 |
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
| loss | ohem_ce_dice |
| dice_weight | 0.25 |
| ohem_thresh | 0.7 |
| ohem_min_kept | 100000 |
| lr_schedule | cosine |
| min_lr_ratio | 0.05 |
| warmup_iters | 1000 |
| ema_decay | 0.999 |
| seed | 42 |
| pixel_acc_test | 0.9275748184506528 |
| macc_test | 0.6948724706474305 |
| latency_ms_mean | 57.23 |
| latency_ms_p50 | 57.23 |
| latency_ms_p90 | 57.63 |
| fps | 17.47 |
| peak_mem_gb | 0.76 |

| Lớp | IoU minival | IoU test |
|---|---:|---:|
| road | 0.8885318304931842 | 0.9301104470423164 |
| sidewalk | 0.5092159333942785 | 0.5899590983984788 |
| building | 0.8019380515779776 | 0.852474964894413 |
| wall | 0.38420404673516056 | 0.3691536642902521 |
| fence | 0.4565810759607116 | 0.5044893387597252 |
| pole | 0.3514043784071919 | 0.48616719125816377 |
| traffic light | 0.2425750680247538 | 0.5378039256380729 |
| traffic sign | 0.47235203518243946 | 0.5031794812726412 |
| vegetation | 0.8163079458987992 | 0.8647462191881685 |
| terrain | 0.424817584170697 | 0.49246711769791085 |
| sky | 0.9365838259191885 | 0.9553108797799877 |
| person | 0.5366184426398105 | 0.633178079112352 |
| rider | 0.361016735875173 | 0.4392537336921455 |
| car | 0.8192876810331147 | 0.87259107049626 |
| truck | 0.5147225394620176 | 0.456359713849882 |
| bus | 0.548361825916653 | 0.7456738431603213 |
| train | 0.001235310886573121 | 0.0 |
| motorcycle | 0.42225554889022193 | 0.5051244398116093 |
| bicycle | 0.457047965766111 | 0.5833917640096871 |

Checkpoint `/kaggle/working/m33/checkpoints/segformer_b0__kaggle_vanh_v7_ohem_ema720_e26_b4_a2/best.pt`

SHA-256 `1a1b71f56d1738d015abfd0f441b082e862196880a071a3be842dbb5c18382cc`
