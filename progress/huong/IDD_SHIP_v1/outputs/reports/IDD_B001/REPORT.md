# Class distribution report: IDD_B001

Rows: 40 ({'valid': 40}); included in stats: 40 (status in ['valid', 'warning']).
Padding share of output: 0.016823; ignore inside image: 0.160779.
Consistency mismatches: 0 (native, informational: 0).

## Target classes

| class | train_id | intended_samples | present_in_output | intended_but_absent | present_not_intended | objects_native | objects_survived | objects_lost | objects_occluded |
|---|---|---|---|---|---|---|---|---|---|
| traffic_light | 6 | 10 | 10 | 0 | 0 | 25 | 25 | 0 | 0 |
| rider | 12 | 38 | 38 | 0 | 0 | 208 | 208 | 0 | 1 |
| motorcycle | 17 | 38 | 38 | 0 | 0 | 187 | 187 | 0 | 0 |
| bicycle | 18 | 11 | 11 | 0 | 0 | 14 | 14 | 0 | 0 |

## Target co-occurrence (samples, output mask)

| class | traffic_light | rider | motorcycle | bicycle |
|---|---|---|---|---|
| traffic_light | 10 | 9 | 9 | 1 |
| rider | 9 | 38 | 37 | 10 |
| motorcycle | 9 | 37 | 38 | 10 |
| bicycle | 1 | 10 | 10 | 11 |

## All classes (output mask, padding excluded from image-area share)

| train_id | class | is_target | samples_present | presence_rate | output_px | share_of_labeled_output | share_of_image_area_excl_padding | mean_px_per_present_sample | median_px_per_present_sample | native_px | share_of_labeled_native |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | road | False | 39 | 0.975 | 9813433 | 0.322634 | 0.270761 | 251626.5 | 248265 | 17534628 | 0.312127 |
| 1 | sidewalk | False | 20 | 0.5 | 414327 | 0.013622 | 0.011432 | 20716.3 | 19750.5 | 646268 | 0.011504 |
| 2 | building | False | 33 | 0.825 | 1993698 | 0.065546 | 0.055008 | 60415.1 | 22871 | 3589279 | 0.063891 |
| 3 | wall | False | 35 | 0.875 | 1329836 | 0.043721 | 0.036691 | 37995.3 | 15893 | 2164903 | 0.038537 |
| 4 | fence | False | 15 | 0.375 | 340628 | 0.011199 | 0.009398 | 22708.5 | 15264 | 670785 | 0.01194 |
| 5 | pole | False | 40 | 1.0 | 411688 | 0.013535 | 0.011359 | 10292.2 | 7512.0 | 777201 | 0.013835 |
| 6 | traffic_light | True | 10 | 0.25 | 13342 | 0.000439 | 0.000368 | 1334.2 | 605.0 | 21461 | 0.000382 |
| 7 | traffic_sign | False | 12 | 0.3 | 19648 | 0.000646 | 0.000542 | 1637.3 | 1705.5 | 32286 | 0.000575 |
| 8 | vegetation | False | 40 | 1.0 | 5989054 | 0.196901 | 0.165243 | 149726.4 | 122021.5 | 11332058 | 0.201717 |
| 9 | terrain | False | 0 | 0.0 | 0 | 0.0 | 0.0 |  |  | 0 | 0.0 |
| 10 | sky | False | 39 | 0.975 | 6047548 | 0.198824 | 0.166857 | 155065.3 | 132635 | 11965950 | 0.213001 |
| 11 | person | False | 30 | 0.75 | 205896 | 0.006769 | 0.005681 | 6863.2 | 1498.5 | 317857 | 0.005658 |
| 12 | rider | True | 38 | 0.95 | 521327 | 0.01714 | 0.014384 | 13719.1 | 5574.0 | 1022432 | 0.0182 |
| 13 | car | False | 38 | 0.95 | 1317266 | 0.043307 | 0.036345 | 34664.9 | 12161.0 | 2471007 | 0.043985 |
| 14 | truck | False | 27 | 0.675 | 651820 | 0.02143 | 0.017984 | 24141.5 | 4444 | 1348406 | 0.024002 |
| 15 | bus | False | 21 | 0.525 | 727145 | 0.023906 | 0.020063 | 34626.0 | 5446 | 1106116 | 0.01969 |
| 16 | train | False | 0 | 0.0 | 0 | 0.0 | 0.0 |  |  | 0 | 0.0 |
| 17 | motorcycle | True | 38 | 0.95 | 557056 | 0.018314 | 0.01537 | 14659.4 | 5820.0 | 1045173 | 0.018605 |
| 18 | bicycle | True | 11 | 0.275 | 62869 | 0.002067 | 0.001735 | 5715.4 | 2022 | 132096 | 0.002351 |

![class_pixel_share.png](class_pixel_share.png)
![target_presence.png](target_presence.png)
![target_pixels_boxplot.png](target_pixels_boxplot.png)
![target_cooccurrence.png](target_cooccurrence.png)

_Descriptive only. Not QC approval._
