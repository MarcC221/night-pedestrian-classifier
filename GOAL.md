# Goal: what we test, and what would convince us

Marc Chehwan, Joseph AbdelKarim. Programming for AI and ML, USJ / ESIB, 2026.

Written on **15 November 2026, before any network was trained**. The same numbers are in
[`configs/protocol.json`](configs/protocol.json), which the code reads. We do not change
them after the experiments start.

## The question

We only damage the visible images, so a thermal-only model is never affected, and a fusion
model beating a visible-only model proves nothing. The real questions are:

1. **On clean images**, is fusion better than both single models (visible only, thermal only)?
2. **When the visible images get worse**, does fusion stay at least as good as thermal only,
   or do the bad visible images drag it down?

## Hypothesis

We think a network that sees both images will be at least as good as the best single model
on clean crops, and will stay close to the thermal-only model when the visible crops are
badly damaged, because it can learn to rely on heat when the visible image carries little
information.

We are less sure about the second part: all models are trained on clean images only, so the
fusion network has never seen a bad visible image and may trust it too much.

## What is fixed

| | |
|---|---|
| Task | crop pair (visible + thermal) -> pedestrian or background |
| Main metric | **balanced accuracy** = (recall + specificity) / 2, decision at score 0 (probability 0.5). F1 is reported next to it. |
| Models | majority class, heat rule (baselines); visible only, thermal only, early fusion, late fusion (networks) |
| Main fusion model | **late fusion** (our two-branch network). Early fusion is reported as the simpler alternative. |
| Training data | **clean images only, for every model.** Same crops, same epochs, same optimiser, same flip augmentation. The best epoch is chosen on the clean validation crops. |
| Seeds | 3 runs: seeds 0, 1, 2. We report mean ± standard deviation. |
| Test set | used once, at the very end. Everything before that is measured on the validation split. |

Degradations of the visible crops (pixels in [0, 1]); the thermal crops are never touched:

| kind | how | level 1 | level 2 | level 3 (strongest) |
|---|---|---:|---:|---:|
| dark | multiply every pixel | x0.5 | x0.25 | x0.1 |
| blur | each pixel becomes the average of the square around it; square size in pixels | 3 | 5 | 9 |
| noise | add Gaussian noise, standard deviation | 0.05 | 0.1 | 0.2 |

## The result that would convince us

All numbers are balanced accuracy on the test split, in points (1 point = 1 %), mean over the 3 seeds.

- **Question 1 is a yes** if, on clean crops, late fusion is at least **1 point** above the
  better of the two single models, and this gap is larger than the standard deviation over
  the seeds of both models.
- **Question 2 is a yes** if, at the strongest level of each of the three degradations:
  - late fusion stays **within 2 points** of thermal only, and
  - late fusion loses at least **10 points less** than visible only
    (loss = score on clean crops minus score on degraded crops).

If one of these is not met, we report it as it is and look for the reason (for example by
checking which kind of crop goes wrong). A fusion network that is dragged down by bad
visible images is a result too; training it with the visible image sometimes removed
("modality dropout") would then be the next thing to try.

## Baselines

- **Majority class:** always the most common answer of the training set. Balanced accuracy 50 % by construction.
- **Heat rule:** "pedestrian" if the mean of the thermal crop reaches a threshold; the threshold
  is the one with the best balanced accuracy on the training crops.

First numbers, validation split, clean crops (`python run_experiment.py configs/baselines.json`):

| model | balanced accuracy | pedestrians found | near negatives rejected | warm negatives rejected | random negatives rejected |
|---|---:|---:|---:|---:|---:|
| majority class | 50.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| heat rule (threshold 0.36) | 56.4 | 54.5 | 79.9 | 30.7 | 70.3 |

The heat rule is fooled by more than two thirds of the warm negatives (cars, lamps, warm
walls), which is what the hard negatives were built for. On the training crops the same
rule reaches 65.4 %: the validation scenes are harder for it. Neither baseline looks at the visible
image, so both give the same score under every degradation.
