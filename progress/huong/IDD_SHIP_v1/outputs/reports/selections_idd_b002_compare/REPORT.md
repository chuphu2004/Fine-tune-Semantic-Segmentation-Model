# Selection class report

Annotation-level presence from `matched_classes`; not pixel metrics.

| selection | class | images | image_rate | polygons | polygon_column |
|---|---|---|---|---|---|
| pool | traffic_light | 475 | 0.074992 | 1084 | traffic_light_polygons |
| pool | rider | 6012 | 0.949163 | 28001 | rider_polygons |
| pool | motorcycle | 6189 | 0.977108 | 31994 | motorcycle_polygons |
| pool | bicycle | 639 | 0.100884 | 765 | bicycle_polygons |
| b002_classblind | traffic_light | 27 | 0.054 | 53 | traffic_light_polygons |
| b002_classblind | rider | 471 | 0.942 | 2032 | rider_polygons |
| b002_classblind | motorcycle | 492 | 0.984 | 2456 | motorcycle_polygons |
| b002_classblind | bicycle | 42 | 0.084 | 53 | bicycle_polygons |
| b002_quota | traffic_light | 146 | 0.292 | 325 | traffic_light_polygons |
| b002_quota | rider | 470 | 0.94 | 2568 | rider_polygons |
| b002_quota | motorcycle | 483 | 0.966 | 2833 | motorcycle_polygons |
| b002_quota | bicycle | 144 | 0.288 | 166 | bicycle_polygons |

## Co-occurrence (images)

| selection | class | traffic_light | rider | motorcycle | bicycle |
|---|---|---|---|---|---|
| pool | traffic_light | 475 | 460 | 457 | 49 |
| pool | rider | 460 | 6012 | 5888 | 596 |
| pool | motorcycle | 457 | 5888 | 6189 | 598 |
| pool | bicycle | 49 | 596 | 598 | 639 |
| b002_classblind | traffic_light | 27 | 26 | 26 | 2 |
| b002_classblind | rider | 26 | 471 | 464 | 39 |
| b002_classblind | motorcycle | 26 | 464 | 492 | 41 |
| b002_classblind | bicycle | 2 | 39 | 41 | 42 |
| b002_quota | traffic_light | 146 | 140 | 140 | 22 |
| b002_quota | rider | 140 | 470 | 459 | 137 |
| b002_quota | motorcycle | 140 | 459 | 483 | 136 |
| b002_quota | bicycle | 22 | 137 | 136 | 144 |

![selection_class_images.png](selection_class_images.png)

_Descriptive only. Not QC approval._
