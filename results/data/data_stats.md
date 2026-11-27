| split | scenes | image pairs | pedestrian crops | background crops | near | warm | random |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 18 | 2184 | 5552 | 5552 | 2214 | 2221 | 1117 |
| val | 3 | 433 | 1336 | 1336 | 533 | 534 | 269 |
| test | 5 | 492 | 1612 | 1612 | 643 | 632 | 337 |

No scene and no image in two splits (checked with sets).
Highest IoU between a background crop and a pedestrian: 0.09969 (rule: below 0.1).
Largest share of a pedestrian inside a background crop: 0.23845 (rule: below 0.25).
