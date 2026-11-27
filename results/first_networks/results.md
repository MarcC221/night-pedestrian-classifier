# first_networks: results on the val split

Seeds: 0. Every number is a percentage (mean ± standard deviation when there are several seeds).
The columns are the damage done to the visible crops; the thermal crops are never damaged.

## balanced_accuracy (our main metric)

| model | clean | dark 0.5 | dark 0.25 | dark 0.1 | blur 3 | blur 5 | blur 9 | noise 0.05 | noise 0.1 | noise 0.2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| majority | 50.0 | 50.0 | 50.0 | 50.0 | 50.0 | 50.0 | 50.0 | 50.0 | 50.0 | 50.0 |
| heat_rule | 56.4 | 56.4 | 56.4 | 56.4 | 56.4 | 56.4 | 56.4 | 56.4 | 56.4 | 56.4 |
| visible | 96.6 | 93.6 | 87.4 | 70.6 | 94.5 | 92.3 | 90.3 | 83.1 | 65.0 | 52.1 |
| thermal | 99.5 | 99.5 | 99.5 | 99.5 | 99.5 | 99.5 | 99.5 | 99.5 | 99.5 | 99.5 |
| early_fusion | 99.2 | 99.3 | 99.3 | 99.0 | 98.9 | 98.5 | 98.0 | 99.1 | 98.2 | 93.8 |
| late_fusion | 99.3 | 99.3 | 99.3 | 99.3 | 99.2 | 99.1 | 99.2 | 99.4 | 99.4 | 99.0 |

## F1

| model | clean | dark 0.5 | dark 0.25 | dark 0.1 | blur 3 | blur 5 | blur 9 | noise 0.05 | noise 0.1 | noise 0.2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| majority | 66.7 | 66.7 | 66.7 | 66.7 | 66.7 | 66.7 | 66.7 | 66.7 | 66.7 | 66.7 |
| heat_rule | 55.6 | 55.6 | 55.6 | 55.6 | 55.6 | 55.6 | 55.6 | 55.6 | 55.6 | 55.6 |
| visible | 96.5 | 93.3 | 85.8 | 58.5 | 94.5 | 92.5 | 90.7 | 79.9 | 46.7 | 8.2 |
| thermal | 99.5 | 99.5 | 99.5 | 99.5 | 99.5 | 99.5 | 99.5 | 99.5 | 99.5 | 99.5 |
| early_fusion | 99.2 | 99.3 | 99.3 | 99.0 | 98.9 | 98.6 | 98.0 | 99.1 | 98.2 | 93.4 |
| late_fusion | 99.3 | 99.3 | 99.3 | 99.3 | 99.2 | 99.1 | 99.2 | 99.4 | 99.4 | 99.0 |

## Clean crops: share of correct answers on each kind of crop

| model | pedestrian | near | warm | random |
|---|---:|---:|---:|---:|
| majority | 100.0 | 0.0 | 0.0 | 0.0 |
| heat_rule | 54.5 | 79.9 | 30.7 | 70.3 |
| visible | 95.8 | 95.9 | 97.9 | 98.9 |
| thermal | 99.9 | 98.3 | 99.6 | 99.3 |
| early_fusion | 99.4 | 97.9 | 99.8 | 99.6 |
| late_fusion | 99.7 | 98.3 | 99.4 | 98.9 |
