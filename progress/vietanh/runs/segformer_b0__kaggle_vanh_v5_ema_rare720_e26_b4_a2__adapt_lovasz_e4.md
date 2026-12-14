# segformer_b0__kaggle_vanh_v5_ema_rare720_e26_b4_a2__adapt_lovasz_e4

VANH · data_v0 · ce_lovasz · rare_crop · cosine (head×4) · eval 720p · Stage2 Adapt

Đối chứng zero-shot: segformer_b0__kaggle_zeroshot. Chọn best.pt theo mIoU minival.

| Trường | Giá trị |
|---|---|
| date | 2026-12-12 |
| run_name | segformer_b0__kaggle_vanh_v5_ema_rare720_e26_b4_a2__adapt_lovasz_e4 |
| commit | N/A |
| model | segformer_b0 |
| data_version | data_v0 |
| change_vs_prev | ce_lovasz · rare_crop · cosine (head×4) · eval 720p · Stage2 Adapt |
| total_iters | 3252 |
| train_hours | 0.4917765581200168 |
| miou_minival | 0.5260294509243252 |
| miou_test | 0.5967971767009295 |
| miou_test_tta | 0.600280678148895 |
| map_test | 0.76309161027852 |
| delta_vs_baseline | 0.1536771274158703 |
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
| lr | 1.5e-05 |
| weight_decay | 0.01 |
| head_lr_mult | 4 |
| loss | ce_lovasz |
| lovasz_weight | 0.5 |
| lr_schedule | cosine |
| min_lr_ratio | 0.1 |
| warmup_iters | 200 |
| ema_decay | 0.999 |
| seed | 42 |
| pixel_acc_test | 0.9276238379869648 |
| macc_test | 0.7199166339166417 |
| latency_ms_mean | 57.09 |
| latency_ms_p50 | 57.14 |
| latency_ms_p90 | 57.46 |
| fps | 17.52 |
| peak_mem_gb | 0.76 |

| Lớp | IoU minival | IoU test |
|---|---:|---:|
| road | 0.8899243037597881 | 0.9336357729923902 |
| sidewalk | 0.5234382740569421 | 0.6071053968170987 |
| building | 0.8030468202701211 | 0.8513412230507098 |
| wall | 0.4037548369848395 | 0.3640668010629332 |
| fence | 0.4548947552796357 | 0.49387931066000007 |
| pole | 0.36408879982280407 | 0.4995269647938142 |
| traffic light | 0.2533041747099572 | 0.555451361240056 |
| traffic sign | 0.48005002227051313 | 0.5163515888296885 |
| vegetation | 0.8158719088538199 | 0.8622121819340033 |
| terrain | 0.4268620081307049 | 0.49175772211670704 |
| sky | 0.9368603470210101 | 0.9551025601806691 |
| person | 0.510228434830698 | 0.6172363696241692 |
| rider | 0.3585794341114587 | 0.45609208018451636 |
| car | 0.8250000457102244 | 0.8770935597618396 |
| truck | 0.5470092942185698 | 0.468330154862201 |
| bus | 0.5658545183617546 | 0.757718882240596 |
| train | 0.003654436485893875 | 0.0 |
| motorcycle | 0.4147350005963978 | 0.4994882530050645 |
| bicycle | 0.4174021520870441 | 0.5327561739611997 |

Checkpoint `/kaggle/working/m33/checkpoints/segformer_b0__kaggle_vanh_v5_ema_rare720_e26_b4_a2__adapt_lovasz_e4/best.pt`

SHA-256 `2542e6e24342bdb2532eb5f8fbb586d792a5aeb724e098fa0e10fbc753a25414`
