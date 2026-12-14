# segformer_b0__kaggle_vanh_ce_light_crop_e20_b4_a2

VANH · data_v0 · CE · crop ưu tiên đèn

Đối chứng zero-shot: segformer_b0__kaggle_zeroshot. Chọn best.pt theo mIoU minival.

| Trường | Giá trị |
|---|---|
| date | 2026-12-08 |
| run_name | segformer_b0__kaggle_vanh_ce_light_crop_e20_b4_a2 |
| commit | N/A |
| model | segformer_b0 |
| data_version | data_v0 |
| change_vs_prev | CE · crop ưu tiên đèn |
| total_iters | 16260 |
| train_hours | 1.2126620827802803 |
| miou_minival | 0.5067574624359499 |
| miou_test | 0.5734280311334192 |
| miou_test_tta | 0.5788434834553245 |
| map_test | 0.7394665882701295 |
| delta_vs_baseline | 0.13030798184836007 |
| status | done |
| accum | 2 |
| base_short | 512 |
| batch_size | 4 |
| crop_size | [512, 512] |
| eval_batch_size | 2 |
| eval_each_epoch | True |
| eval_interval | 2500 |
| light_crop | True |
| max_iters | 20000 |
| name | segformer_b0 |
| num_workers | 2 |
| precision | fp16 |
| time_budget_hours | 6 |
| arch | segformer |
| init | cityscapes |
| hf_id | nvidia/segformer-b0-finetuned-cityscapes-1024-1024 |
| lr | 6e-05 |
| weight_decay | 0.01 |
| head_lr_mult | 10 |
| loss | ce |
| warmup_iters | 1500 |
| seed | 42 |
| pixel_acc_test | 0.9245560000604358 |
| macc_test | 0.6594170682479733 |
| latency_ms_mean | 19.84 |
| latency_ms_p50 | 19.76 |
| latency_ms_p90 | 19.91 |
| fps | 50.42 |
| peak_mem_gb | 0.4 |

| Lớp | IoU minival | IoU test |
|---|---:|---:|
| road | 0.8965013700471305 | 0.9375610254309731 |
| sidewalk | 0.5413955851429516 | 0.6184750335109481 |
| building | 0.7860838748900494 | 0.8376807832836984 |
| wall | 0.4200706076354797 | 0.367944365469684 |
| fence | 0.44301659332675714 | 0.4866711668785791 |
| pole | 0.2789671560006225 | 0.3878139636779326 |
| traffic light | 0.19674912301433772 | 0.4479982731780423 |
| traffic sign | 0.4117429515360019 | 0.4378156037327691 |
| vegetation | 0.8056009533266474 | 0.8524176099515272 |
| terrain | 0.39193771723637816 | 0.46722699008046215 |
| sky | 0.925714575998579 | 0.9511678561825543 |
| person | 0.49440710068483334 | 0.594658840356809 |
| rider | 0.3911846601695988 | 0.44844211582409005 |
| car | 0.8299930152700356 | 0.8736032503356083 |
| truck | 0.5172441713416263 | 0.47004047667711996 |
| bus | 0.6067627772497464 | 0.736548784825152 |
| train | 0.0 | 0.0 |
| motorcycle | 0.31609233524592883 | 0.46139058861753396 |
| bicycle | 0.37492721816634567 | 0.5176758635214828 |

Checkpoint `/kaggle/working/m33/checkpoints/segformer_b0__kaggle_vanh_ce_light_crop_e20_b4_a2/best.pt`

SHA-256 `e0e433e2ef0ec6132703e824b44c3519d1a7a1599a846ef8499771a881cd7aa3`
