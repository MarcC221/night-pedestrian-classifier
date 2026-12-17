# Look closer: the mistakes of late_fusion

Model: `checkpoints/first_networks/late_fusion_seed0.pt`. Crops: `data/processed/crops_val.pt`, 2672 crop pairs. 19 wrong answers, the ones the model was most sure about first.

| # | image | scene | the crop is | the model said | sure | to help group it |
|---:|---|---|---|---|---:|---|
| 1 | 090481 | 09 | warm | pedestrian | 100 % | 0 % of a pedestrian inside the crop |
| 2 | 090346 | 09 | near | pedestrian | 100 % | 27 % of a pedestrian inside the crop |
| 3 | 090481 | 09 | random | pedestrian | 100 % | 0 % of a pedestrian inside the crop |
| 4 | 030041 | 03 | near | pedestrian | 100 % | 22 % of a pedestrian inside the crop |
| 5 | 030231 | 03 | pedestrian | background | 100 % | a pedestrian 143 px tall |
| 6 | 090997 | 09 | near | pedestrian | 99 % | 0 % of a pedestrian inside the crop |
| 7 | 030362 | 03 | pedestrian | background | 99 % | a pedestrian 191 px tall |
| 8 | 050261 | 05 | near | pedestrian | 98 % | 33 % of a pedestrian inside the crop |
| 9 | 090922 | 09 | random | pedestrian | 97 % | 35 % of a pedestrian inside the crop |
| 10 | 050256 | 05 | near | pedestrian | 97 % | 25 % of a pedestrian inside the crop |
| 11 | 090506 | 09 | warm | pedestrian | 96 % | 0 % of a pedestrian inside the crop |
| 12 | 090711 | 09 | random | pedestrian | 93 % | 0 % of a pedestrian inside the crop |
| 13 | 050346 | 05 | near | pedestrian | 93 % | 20 % of a pedestrian inside the crop |
| 14 | 090066 | 09 | near | pedestrian | 88 % | 8 % of a pedestrian inside the crop |
| 15 | 090506 | 09 | near | pedestrian | 69 % | 36 % of a pedestrian inside the crop |
| 16 | 050016 | 05 | near | pedestrian | 66 % | 9 % of a pedestrian inside the crop |
| 17 | 090461 | 09 | warm | pedestrian | 57 % | 0 % of a pedestrian inside the crop |
| 18 | 030131 | 03 | pedestrian | background | 54 % | a pedestrian 182 px tall |
| 19 | 030286 | 03 | pedestrian | background | 50 % | a pedestrian 115 px tall |
