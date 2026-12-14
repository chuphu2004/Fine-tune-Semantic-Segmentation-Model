# Class distribution report: IDD_B002

Rows: 500 ({'valid': 496, 'warning': 4}); included in stats: 500 (status in ['valid', 'warning']).
Padding share of output: 0.018187; ignore inside image: 0.164907.
Consistency mismatches: 0 (native, informational: 0).

## Target classes

| class | train_id | intended_samples | present_in_output | intended_but_absent | present_not_intended | objects_native | objects_survived | objects_lost | objects_occluded |
|---|---|---|---|---|---|---|---|---|---|
| traffic_light | 6 | 146 | 145 | 1 | 0 | 323 | 323 | 0 | 2 |
| rider | 12 | 470 | 470 | 0 | 0 | 2564 | 2564 | 0 | 4 |
| motorcycle | 17 | 483 | 483 | 0 | 0 | 2820 | 2816 | 4 | 13 |
| bicycle | 18 | 144 | 141 | 3 | 0 | 163 | 163 | 0 | 3 |

## Target co-occurrence (samples, output mask)

| class | traffic_light | rider | motorcycle | bicycle |
|---|---|---|---|---|
| traffic_light | 145 | 139 | 139 | 22 |
| rider | 139 | 470 | 459 | 135 |
| motorcycle | 139 | 459 | 483 | 133 |
| bicycle | 22 | 135 | 133 | 141 |

## All classes (output mask, padding excluded from image-area share)

| train_id | class | is_target | samples_present | presence_rate | output_px | share_of_labeled_output | share_of_image_area_excl_padding | mean_px_per_present_sample | median_px_per_present_sample | native_px | share_of_labeled_native |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | road | False | 492 | 0.984 | 121812523 | 0.322416 | 0.269247 | 247586.4 | 251551.5 | 225101955 | 0.320914 |
| 1 | sidewalk | False | 255 | 0.51 | 5630005 | 0.014902 | 0.012444 | 22078.5 | 14910 | 10234348 | 0.014591 |
| 2 | building | False | 466 | 0.932 | 35933001 | 0.095108 | 0.079424 | 77109.4 | 51591.0 | 69955401 | 0.099731 |
| 3 | wall | False | 388 | 0.776 | 11354567 | 0.030053 | 0.025097 | 29264.3 | 12976.0 | 21971142 | 0.031323 |
| 4 | fence | False | 174 | 0.348 | 2852074 | 0.007549 | 0.006304 | 16391.2 | 8694.5 | 5391050 | 0.007686 |
| 5 | pole | False | 495 | 0.99 | 4968464 | 0.013151 | 0.010982 | 10037.3 | 8082 | 9539248 | 0.0136 |
| 6 | traffic_light | True | 145 | 0.29 | 198467 | 0.000525 | 0.000439 | 1368.7 | 596 | 384976 | 0.000549 |
| 7 | traffic_sign | False | 217 | 0.434 | 428780 | 0.001135 | 0.000948 | 1975.9 | 762 | 751342 | 0.001071 |
| 8 | vegetation | False | 496 | 0.992 | 84862661 | 0.224616 | 0.187575 | 171094.1 | 155647.5 | 158321828 | 0.22571 |
| 9 | terrain | False | 0 | 0.0 | 0 | 0.0 | 0.0 |  |  | 0 | 0.0 |
| 10 | sky | False | 493 | 0.986 | 57534905 | 0.152284 | 0.127172 | 116703.7 | 99799 | 105418060 | 0.150288 |
| 11 | person | False | 389 | 0.778 | 3414419 | 0.009037 | 0.007547 | 8777.4 | 2712 | 6981886 | 0.009954 |
| 12 | rider | True | 470 | 0.94 | 4582442 | 0.012129 | 0.010129 | 9749.9 | 3079.5 | 8247596 | 0.011758 |
| 13 | car | False | 452 | 0.904 | 23297046 | 0.061663 | 0.051494 | 51542.1 | 25301.5 | 40862807 | 0.058256 |
| 14 | truck | False | 316 | 0.632 | 7503100 | 0.019859 | 0.016584 | 23744.0 | 6087.0 | 13716884 | 0.019555 |
| 15 | bus | False | 211 | 0.422 | 6166434 | 0.016321 | 0.01363 | 29224.8 | 4980 | 10564753 | 0.015062 |
| 16 | train | False | 0 | 0.0 | 0 | 0.0 | 0.0 |  |  | 0 | 0.0 |
| 17 | motorcycle | True | 483 | 0.966 | 6977885 | 0.018469 | 0.015423 | 14447.0 | 6511 | 13373999 | 0.019067 |
| 18 | bicycle | True | 141 | 0.282 | 295291 | 0.000782 | 0.000653 | 2094.3 | 584 | 621762 | 0.000886 |

![class_pixel_share.png](class_pixel_share.png)
![target_presence.png](target_presence.png)
![target_pixels_boxplot.png](target_pixels_boxplot.png)
![target_cooccurrence.png](target_cooccurrence.png)

_Descriptive only. Not QC approval._
